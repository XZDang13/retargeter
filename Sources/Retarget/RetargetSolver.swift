// Batched causal IK on a compute device (`Kernels/retarget_ik.slang`).

import Compute
import Core
import Kinematics

/// A solved robot trajectory at the source frame rate.
public struct RobotTrajectory: Sendable {
    public var fps: Double
    public var root: [Transform]
    public var q: [[Double]]
    /// Final weighted tracking cost per frame (sum of squared residuals).
    public var cost: [Double]

    public var frameCount: Int { root.count }

    public init(fps: Double, root: [Transform], q: [[Double]], cost: [Double]) {
        self.fps = fps
        self.root = root
        self.q = q
        self.cost = cost
    }
}

/// Human contact inputs of one clip for the realtime dynamics term: per frame, the 8 sole corners (left foot
/// then right, heel corners first; true while the human heel / toe above them touches) and per robot link a
/// mapped body-part contact (feet excluded).
public struct RealtimeContacts: Sendable {
    public var sole: [[Bool]]
    public var link: [[Bool]]

    public init(sole: [[Bool]], link: [[Bool]]) {
        self.sole = sole
        self.link = link
    }
}

public final class RetargetSolver {
    public let setup: RetargetSetup
    let device: ComputeDevice
    let kernel: Kernel
    let cooperative: Bool
    var model: [String: DeviceBuffer]
    let scratch: [String: ScratchBuffer]
    /// Per foot: link and the bottoms of its four collision spheres (link frame), heel corners first.
    public let soles: [(link: Int, points: [Vec3])]
    /// Self-collision rows (GPU solver, with `geometry` and a solver `collision` weight): per row the link pairs
    /// between two body parts (sharing one residual) and the clearance kept.
    public let collisionRows: [(pairs: [(Int, Int)], margin: Double, armOnly: Bool)]
    /// The leading rows that join the two legs (the rest have an arm).
    public let legCollisionRows: Int
    /// The joints that move an arm out of the trunk or the legs: shoulders and elbows (not the wrists).
    static func isCollisionArmDof(_ robot: RobotModel, _ d: Int) -> Bool {
        let name = robot.links.first { $0.dofIndex == d }?.name ?? ""
        return name.contains("shoulder") || name.contains("elbow")
    }
    /// Rows of the collision pairs in the cooperative kernel (RT_COLLISION_ROWS).
    static let maxCollisionRows = 30

    public init(device: ComputeDevice, setup: RetargetSetup, geometry: RobotGeometry? = nil) throws {
        self.device = device
        self.setup = setup
        // GPU: one cooperating 32-thread group per stream; CPU: one thread per stream (no group barriers).
        cooperative = device.backend.isGPU
        kernel = try device.loadKernel(module: cooperative ? "retarget_ik_group" : "retarget_ik",
                                       entryPoint: cooperative ? "solveGroup" : "solve")
        let robot = setup.robot
        guard robot.links.count <= 40, robot.dofCount <= 32, setup.chains.allSatisfy({ $0.count <= 16 }),
              setup.mapping.targets.count <= 24 else {
            throw ComputeError(message: "exceeds retarget_ik limits (40 links, 32 dofs, chains of 16, 24 targets)")
        }
        let links = robot.links
        let limits = robot.links.compactMap { link in link.dofIndex.map { ($0, link.limits!) } }.sorted { $0.0 < $1.0 }
        var chainStart: [Int32] = [], chainCount: [Int32] = [], chainLinks: [Int32] = []
        for chain in setup.chains {
            chainStart.append(Int32(chainLinks.count))
            chainCount.append(Int32(chain.count))
            chainLinks += chain.map { Int32($0) }
        }
        model = [
            "linkParent": try device.makeBuffer(links.map { Int32($0.parent ?? -1) }),
            "linkDof": try device.makeBuffer(links.map { Int32($0.dofIndex ?? -1) }),
            "jointOriginRot": try device.makeBuffer(links.map { $0.jointOrigin.rotation.device }),
            "jointOriginPos": try device.makeBuffer(links.map { $0.jointOrigin.translation.device }),
            "jointToChildRot": try device.makeBuffer(links.map { $0.jointToChild.rotation.device }),
            "jointToChildPos": try device.makeBuffer(links.map { $0.jointToChild.translation.device }),
            "jointAxis": try device.makeBuffer(links.map { link -> SIMD4<Float> in
                if case .revolute(let a) = link.joint { return a.device }
                return SIMD4(0, 0, 1, 0)
            }),
            "dofLimit": try device.makeBuffer(setup.mapping.solverLimits(robot).map { SIMD2(Float($0.lower), Float($0.upper)) }),
            "targetLink": try device.makeBuffer(setup.robotLink.map { Int32($0) }),
            "targetTwist": try device.makeBuffer(setup.mapping.targets.map { t in
                SIMD4(Float(t.twistAxis.x), Float(t.twistAxis.y), Float(t.twistAxis.z), Float(t.twist))
            }),
            "chainStart": try device.makeBuffer(chainStart),
            "chainCount": try device.makeBuffer(chainCount),
            "chainLinks": try device.makeBuffer(chainLinks.isEmpty ? [0] : chainLinks),
        ]
        var soles: [(link: Int, points: [Vec3])] = []
        for side in ["left", "right"] {
            guard let foot = robot.linkIndex(named: "\(side)_ankle_roll_link") else { continue }
            let points = robot.links[foot].collisions.compactMap { c -> Vec3? in
                guard case .sphere(let r) = c.shape else { return nil }
                return c.origin.translation - Vec3(0, 0, r)
            }.sorted { $0.x < $1.x }
            if points.count == 4 { soles.append((foot, points)) }
        }
        self.soles = soles
        // Self-collision rows: the validator's link pairs whose enclosing capsules (plus the clearance) are apart at
        // rest, grouped by the two body parts they join, one row per part pair. Parts: per side upper arm, forearm,
        // hand, hip (pitch / roll links), thigh, shin, foot; the trunk (pelvis, waist, torso). Rows: leg against the
        // other leg (thigh and below), an arm part against the trunk, against the legs (either side, hips included)
        // and against the other arm. One row per pair would need ~150 rows; a part pair's links share one row whose
        // residual is the root of their summed squared barriers (the deepest pair alone made the arms jitter as
        // the deepest one changed).
        let s = setup.mapping.solver
        var rows: [(pairs: [(Int, Int)], margin: Double, armOnly: Bool)] = []
        if cooperative, s.collision > 0, let geometry {
            func part(_ l: Int) -> (side: Int32, kind: String)? {
                let name = links[l].name
                let side: Int32 = name.hasPrefix("left_") ? 1 : name.hasPrefix("right_") ? 2 : 0
                for (key, kind) in [("shoulder", "upper"), ("elbow", "fore"), ("wrist", "hand"), ("hand", "hand"),
                                    ("hip_yaw", "thigh"), ("hip", "hip"), ("knee", "shin"), ("ankle", "foot"), ("toe", "foot")]
                    where name.contains(key) { return side == 0 ? nil : (side, kind) }
                return ["pelvis", "waist", "torso"].contains(where: name.contains) ? (0, "trunk") : nil
            }
            let arm: Set<String> = ["upper", "fore", "hand"], leg: Set<String> = ["thigh", "shin", "foot"]
            let rest = robot.forwardKinematics(root: robot.defaultRootPose, q: Array(repeating: 0, count: robot.dofCount))
            var groups: [String: (pairs: [(Int, Int)], margin: Double, armOnly: Bool)] = [:], order: [String] = []
            for (a, b) in geometry.collisionPairs {
                guard let pa = part(a), let pb = part(b), let ca = geometry.outerCapsules[a], let cb = geometry.outerCapsules[b] else { continue }
                var key: String?, margin = s.collisionMargin, armOnly = false
                let name = { (p: (side: Int32, kind: String)) in "\(p.side)\(p.kind)" }
                if leg.contains(pa.kind) && leg.contains(pb.kind) && pa.side != pb.side {
                    key = [name(pa), name(pb)].sorted().joined(separator: "|")
                    margin += s.legCollisionMargin
                } else if arm.contains(pa.kind) || arm.contains(pb.kind) {
                    let (x, y) = arm.contains(pa.kind) ? (pa, pb) : (pb, pa)
                    if y.kind == "trunk" { key = name(x) + "|trunk"; armOnly = true }
                    else if leg.contains(y.kind) || y.kind == "hip" { key = name(x) + "|legs"; armOnly = true }
                    else if arm.contains(y.kind) && y.side != x.side { key = [name(x), name(y)].sorted().joined(separator: "|") }
                }
                guard let key, RobotGeometry.penetration(ca, rest[a], cb, rest[b]) < -margin else { continue }
                if groups[key] == nil { order.append(key); groups[key] = ([], margin, armOnly) }
                groups[key]!.pairs.append((a, b))
            }
            // The legs' rows first: a solve may use those alone (`armCollision: false`).
            let all = order.map { groups[$0]! }
            let legs = all.filter { row in row.pairs.allSatisfy { RobotGeometry.isLegPair(robot, $0.0, $0.1) } }
            rows = legs + all.filter { row in !row.pairs.allSatisfy { RobotGeometry.isLegPair(robot, $0.0, $0.1) } }
            guard rows.count <= Self.maxCollisionRows else {
                throw ComputeError(message: "\(rows.count) self-collision rows exceed retarget_ik_group's \(Self.maxCollisionRows)")
            }
        }
        collisionRows = rows
        legCollisionRows = rows.filter { row in row.pairs.allSatisfy { RobotGeometry.isLegPair(robot, $0.0, $0.1) } }.count
        if cooperative {   // dynamics inputs exist only in the cooperative kernel
            model["linkCom"] = try device.makeBuffer(links.map { l -> SIMD4<Float> in
                let c = l.inertial?.centerOfMass ?? .zero
                return SIMD4(Float(c.x), Float(c.y), Float(c.z), Float(l.inertial?.mass ?? 0))
            })
            model["linkAncestors"] = try device.makeBuffer(links.indices.map { l -> SIMD2<UInt32> in
                var mask = SIMD2<UInt32>(0, 0)
                var i: Int? = l
                while let k = i {
                    if k < 32 { mask.x |= 1 << UInt32(k) } else { mask.y |= 1 << UInt32(k - 32) }
                    i = links[k].parent
                }
                return mask
            })
            // Arm membership (branch switch): links of the shoulder / elbow / wrist chains, by side.
            func arm(_ link: Int) -> Int32 {
                let name = links[link].name
                guard ["shoulder", "elbow", "wrist"].contains(where: name.contains) else { return 0 }
                return name.hasPrefix("left_") ? 1 : name.hasPrefix("right_") ? 2 : 0
            }
            model["dofArm"] = try device.makeBuffer((0..<robot.dofCount).map { d in arm(links.firstIndex { $0.dofIndex == d }!) })
            model["targetArm"] = try device.makeBuffer(setup.robotLink.map(arm))
            model["soleLink"] = try device.makeBuffer(soles.count == 2 ? soles.map { Int32($0.link) } : [0, 0])
            model["solePoint"] = try device.makeBuffer(soles.count == 2 ? soles.flatMap { $0.points.map { $0.device } }
                                                                       : [SIMD4<Float>](repeating: .zero, count: 8))
            func f4(_ v: Vec3, _ w: Double) -> SIMD4<Float> { SIMD4(Float(v.x), Float(v.y), Float(v.z), Float(w)) }
            let outer = geometry?.outerCapsules ?? [Capsule?](repeating: nil, count: links.count)
            let flat = rows.flatMap(\.pairs)
            model["collisionPairs"] = try device.makeBuffer(flat.isEmpty ? [SIMD2<Int32>(0, 0)] : flat.map { SIMD2(Int32($0.0), Int32($0.1)) })
            var first: Int32 = 0
            model["collisionRowRange"] = try device.makeBuffer(rows.isEmpty ? [SIMD2<Int32>(0, 0)] : rows.map { row -> SIMD2<Int32> in
                defer { first += Int32(row.pairs.count) }
                return SIMD2(first, Int32(row.pairs.count))
            })
            model["collisionRowMargin"] = try device.makeBuffer(rows.isEmpty ? [Float(0)] : rows.map { Float($0.margin) })
            model["collisionRowArmOnly"] = try device.makeBuffer(rows.isEmpty ? [Int32(0)] : rows.map { Int32($0.armOnly ? 1 : 0) })
            model["collisionArmDof"] = try device.makeBuffer((0..<robot.dofCount).map { d in Int32(Self.isCollisionArmDof(robot, d) ? 1 : 0) })
            model["linkSegment"] = try device.makeBuffer(OfflineSolver.linkSegments(setup).segments)
            model["capsuleA"] = try device.makeBuffer(outer.map { c in c.map { f4($0.a, $0.radius) } ?? .zero })
            model["capsuleB"] = try device.makeBuffer(outer.map { c in c.map { f4($0.b, $0.radius) } ?? .zero })
            model["medianRadius"] = try device.makeBuffer((geometry?.capsules ?? outer).map { Float($0?.radius ?? 0) })
        }
        scratch = Dictionary(uniqueKeysWithValues: [
            "targetWeight", "streamFrameOffset", "streamFrameCount", "goalPos", "goalRot", "stateRootPos", "stateRootRot",
            "stateQ", "stateValid", "outRootPos", "outRootRot", "outQ", "outCost",
            "soleContact", "linkContactRT", "streamFps", "streamTiming", "stateLinkCom", "stateHistory", "stateBranchQ", "stateBranch", "jacobianScratch",
        ].map { ($0, ScratchBuffer(device: device)) })
    }

    /// Solves every clip from a cold start. `goals[clip][frame][target]`; `weights` overrides the mapping
    /// weights (pos, rot) per target, e.g. for position-only solves.
    /// `contacts` (per clip) enables the causal dynamics term (GPU variant only). `armCollision: false` keeps only the
    /// legs apart (the offline warm start: the offline solver separates the arms itself, and starting it from arms
    /// already pushed out raised its arm jerk ~20 % without fewer overlaps).
    public func solve(goals: [[[Transform]]], fps: [Double], weights: [SIMD2<Float>]? = nil,
                      iterations: Int? = nil, contacts: [RealtimeContacts]? = nil, armCollision: Bool = true) throws -> [RobotTrajectory] {
        let streams = goals.count, n = setup.robot.dofCount, L = setup.robot.links.count
        func zeros<V: BitwiseCopyable>(_ name: String, _ value: V, _ count: Int) throws -> DeviceBuffer {
            try scratch[name]!.upload([V](repeating: value, count: max(1, count)))
        }
        let state = StreamState(
            rootPos: try zeros("stateRootPos", SIMD4<Float>.zero, streams),
            rootRot: try zeros("stateRootRot", SIMD4<Float>(0, 0, 0, 1), streams),
            q: try zeros("stateQ", Float(0), streams * n),
            linkCom: try scratch["stateLinkCom"]!.ensure(SIMD4<Float>.self, count: max(1, streams * 16 * L)),
            history: try zeros("stateHistory", Int32(0), streams),
            branchQ: try scratch["stateBranchQ"]!.ensure(Float.self, count: max(1, streams * n)),
            branch: try zeros("stateBranch", Int32(0), 16 * streams))
        let solved = try run(goals: goals, fps: fps, valid: [Int32](repeating: 0, count: streams), state: state,
                             weights: weights, iterations: iterations, contacts: contacts, armCollision: armCollision)
        return goals.indices.map { c in
            RobotTrajectory(fps: fps[c], root: solved[c].map(\.root), q: solved[c].map(\.q), cost: solved[c].map(\.cost))
        }
    }

    /// Device state carried between calls per stream: root, joints, and the CoM history of the dynamics term.
    struct StreamState {
        var rootPos: DeviceBuffer
        var rootRot: DeviceBuffer
        var q: DeviceBuffer
        var linkCom: DeviceBuffer
        var history: DeviceBuffer
        /// Arm branch switch: the incoming branch's joints, and the blend progress per arm.
        var branchQ: DeviceBuffer
        var branch: DeviceBuffer
    }

    /// Device copies of `factorStructure` per (weights, dynamics), built on first use.
    var structures: [[Float]: DeviceBuffer] = [:]

    func structureBuffer(weights w: [SIMD2<Float>], dynamics: Bool, collisionRows rows: Int) throws -> DeviceBuffer {
        let key: [Float] = w.flatMap { [$0.x, $0.y] } + [dynamics ? 1 : 0, Float(rows)]
        if let buffer = structures[key] { return buffer }
        let buffer = try device.makeBuffer(factorStructure(weights: w, dynamics: dynamics, collisionRows: rows))
        structures[key] = buffer
        return buffer
    }

    /// One dispatch: every stream solves its frames in order, starting from `state` where `valid[stream]` is set
    /// (else from a cold start) and leaving its last pose there.
    func run(goals: [[[Transform]]], fps: [Double], valid: [Int32], state: StreamState, weights: [SIMD2<Float>]?,
             iterations: Int?, contacts: [RealtimeContacts]?, armCollision: Bool = true) throws -> [[(root: Transform, q: [Double], cost: Double)]] {
        let rows = armCollision ? collisionRows.count : legCollisionRows
        let T = setup.mapping.targets.count, n = setup.robot.dofCount
        var offsets: [Int32] = [], counts: [Int32] = []
        var goalPos: [SIMD4<Float>] = [], goalRot: [SIMD4<Float>] = []
        for clip in goals {
            offsets.append(Int32(goalPos.count / T))
            counts.append(Int32(clip.count))
            for frame in clip {
                precondition(frame.count == T)
                for goal in frame {
                    goalPos.append(goal.translation.device)
                    goalRot.append(goal.rotation.device)
                }
            }
        }
        let streams = goals.count, frames = goalPos.count / T
        precondition(fps.count == streams, "one frame rate per stream")
        // Streams without frames (idle teleop slots) start at frame 0 and leave their state as it is.
        offsets = offsets.map { min($0, Int32(max(0, frames - 1))) }
        let w = weights ?? setup.mapping.targets.map { SIMD2(Float($0.positionWeight), Float($0.rotationWeight)) }
        let s = setup.mapping.solver
        func buf<V: BitwiseCopyable>(_ name: String, _ values: [V]) throws -> DeviceBuffer { try scratch[name]!.upload(values) }
        func out<V: BitwiseCopyable>(_ name: String, _ type: V.Type, _ count: Int) throws -> DeviceBuffer {
            try scratch[name]!.ensure(type, count: count)
        }
        let L = setup.robot.links.count
        var soleContact: [Float] = [], linkContact: [Float] = []
        if let contacts {
            for clip in contacts {
                for f in clip.sole.indices {
                    soleContact += clip.sole[f].map { $0 ? 1 : 0 }
                    linkContact += clip.link[f].map { $0 ? 1 : 0 }
                }
            }
            precondition(soleContact.count == frames * 8 && linkContact.count == frames * L, "contacts must cover every frame")
        }
        // Frame-rate-dependent timings, per stream (a batch may mix frame rates; each stream solves as it would
        // alone): accelerations over frames t, t - K, t - 2K (K ≈ dynamics_stride s; the history ring holds 16
        // frames, so a stream whose 2K does not fit gets no dynamics rows), and the arm branch-switch timings.
        func inFrames(_ seconds: Double, _ rate: Double) -> UInt32 { UInt32(max(1, Int((seconds * rate).rounded()))) }
        let strides = fps.map { rate -> UInt32 in
            let K = inFrames(s.dynamicsStride, rate)
            return 2 * K < 16 ? K : 0
        }
        let timing = zip(fps, strides).flatMap { rate, K -> [UInt32] in
            [K, inFrames(s.branchInterval, rate), s.branchBlend > 0 ? inFrames(s.branchBlend, rate) : 0,
             inFrames(s.branchKeep, rate), inFrames(s.branchDwell, rate)]
        }
        let dynamics = contacts != nil && soles.count == 2 && strides.contains { $0 > 0 } ? s.dynamics : 0
        let rootPosOut = try out("outRootPos", SIMD4<Float>.self, max(1, frames))
        let rootRotOut = try out("outRootRot", SIMD4<Float>.self, max(1, frames))
        let qOut = try out("outQ", Float.self, max(1, frames * n))
        let costOut = try out("outCost", Float.self, max(1, frames))
        var arguments: [KernelArgument] = model.map { .buffer($0.key, $0.value) }
        arguments += [
            .buffer("targetWeight", try buf("targetWeight", w)),
            .buffer("streamFrameOffset", try buf("streamFrameOffset", offsets)),
            .buffer("streamFrameCount", try buf("streamFrameCount", counts)),
            .buffer("goalPos", try buf("goalPos", goalPos.isEmpty ? [.zero] : goalPos)),
            .buffer("goalRot", try buf("goalRot", goalRot.isEmpty ? [SIMD4(0, 0, 0, 1)] : goalRot)),
            .buffer("stateRootPos", state.rootPos), .buffer("stateRootRot", state.rootRot), .buffer("stateQ", state.q),
            .buffer("stateValid", try buf("stateValid", valid)),
            .buffer("outRootPos", rootPosOut), .buffer("outRootRot", rootRotOut), .buffer("outQ", qOut),
            .buffer("outCost", costOut),
            .value("numStreams", UInt32(streams)), .value("numLinks", UInt32(setup.robot.links.count)),
            .value("numDofs", UInt32(n)), .value("numTargets", UInt32(T)), .value("rootTarget", UInt32(setup.rootTarget)),
            .value("iterations", UInt32(iterations ?? s.iterations)), .value("coldIterations", UInt32(50)),
            .value("damping", Float(s.damping)),
            .value("smoothness", Float(s.smoothness)), .value("posture", Float(s.posture)),
            .value("limitMargin", Float(s.limitMargin)), .value("limitWeight", Float(s.limitWeight)),
        ]
        if cooperative {
            arguments += [
                .buffer("soleContact", try buf("soleContact", soleContact.isEmpty ? [Float(0)] : soleContact)),
                .buffer("linkContactRT", try buf("linkContactRT", linkContact.isEmpty ? [Float(0)] : linkContact)),
                .buffer("streamFps", try buf("streamFps", fps.map(Float.init))),
                .buffer("factorStructure", try structureBuffer(weights: w, dynamics: dynamics > 0, collisionRows: rows)),
                .buffer("stateLinkCom", state.linkCom), .buffer("stateHistory", state.history),
                .value("dynamicsWeight", Float(dynamics)),
                .buffer("streamTiming", try buf("streamTiming", timing.isEmpty ? [UInt32(0)] : timing)),
                .value("friction", Float(s.friction)), .value("totalMass", Float(setup.robot.totalMass)),
                .value("contactIterations", UInt32(s.contactIterations)),
                .buffer("stateBranchQ", state.branchQ), .buffer("stateBranch", state.branch),
                .value("branchError", Float(s.branchError)), .value("branchIterations", UInt32(s.branchIterations)),
                .value("branchHysteresis", Float(s.branchHysteresis)),
                .value("numCollisionRows", UInt32(rows)), .value("collisionWeight", Float(s.collision)),
                .value("collisionBand", Float(s.collisionBand)),
            ]
            if device.backend == .metal {
                // The dense Jacobian, in device memory on Metal (retarget_ik_group.slang: GJ, JACOBIAN_SIZE).
                let jacobianSize = (6 * 24 + 6 + Self.maxCollisionRows) * (6 + 32)
                arguments.append(.buffer("jacobianScratch", try out("jacobianScratch", Float.self, streams * jacobianSize)))
            }
        }
        try device.dispatch(kernel, threads: cooperative ? streams * 32 : streams, arguments: arguments)
        guard frames > 0 else { return goals.map { _ in [] } }
        let rp = try rootPosOut.download(as: SIMD4<Float>.self, count: frames)
        let rr = try rootRotOut.download(as: SIMD4<Float>.self, count: frames)
        let qs = try qOut.download(as: Float.self, count: frames * n)
        let cost = try costOut.download(as: Float.self, count: frames)
        return goals.indices.map { c in
            (Int(offsets[c])..<(Int(offsets[c]) + Int(counts[c]))).map { f in
                (Transform(rotation: Quat(device: rr[f]).normalized, translation: Vec3(device: rp[f])),
                 (0..<n).map { Double(qs[f * n + $0]) }, Double(cost[f]))
            }
        }
    }

    /// The cooperative kernel's sparsity structure for target weights `w` (and the dynamics rows when `dynamics`),
    /// laid out as `factorStructure` in `Kernels/retarget_ik_group.slang` reads it: a 9-word header (pair count,
    /// offsets of pairs, column masks, elimination positions, factor column starts, columns, row starts, rows; the
    /// factor entry count), then the arrays. The same algorithm the kernel used to run on one lane.
    func factorStructure(weights w: [SIMD2<Float>], dynamics: Bool, collisionRows count: Int) -> [UInt32] {
        let n = setup.robot.dofCount, nv = 6 + n, T = setup.mapping.targets.count
        let dofOfLink = setup.robot.links.map { $0.dofIndex ?? -1 }
        var mask = [UInt64](repeating: 0, count: nv)
        for a in 0..<nv {
            for t in 0..<T {
                let touches = a < 6 || setup.chains[t].contains { dofOfLink[$0] == a - 6 }
                guard touches else { continue }
                if w[t].x != 0 { mask[a] |= 1 << UInt64(2 * t) }
                if w[t].y != 0 && a >= 3 { mask[a] |= 1 << UInt64(2 * t + 1) }   // rotation rows ignore the root position
            }
            if dynamics { mask[a] |= 3 << UInt64(2 * T) }
        }
        // Self-collision rows from row 6 T + 6, three per triple: the root rotation and the joints above the links
        // of the row's pairs.
        let parents = setup.robot.links.map(\.parent)

        func dofsAbove(_ link: Int) -> Set<Int> {
            var out = Set<Int>(), i: Int? = link
            while let k = i { if dofOfLink[k] >= 0 { out.insert(dofOfLink[k]) }; i = parents[k] }
            return out
        }
        for (r, row) in collisionRows.prefix(count).enumerated() {
            let bit = UInt64(1) << UInt64(2 * T + 2 + r / 3)
            for a in 3..<6 { mask[a] |= bit }
            for (x, y) in row.pairs {
                for d in dofsAbove(x).union(dofsAbove(y)) where !row.armOnly || Self.isCollisionArmDof(setup.robot, d) { mask[6 + d] |= bit }
            }
        }
        var pairs: [UInt32] = []
        for a in 0..<nv { for b in a..<nv where mask[a] & mask[b] != 0 { pairs.append(UInt32(a | (b << 8))) } }
        // Heaviest first (shared triples), stable, so the lanes' round-robin share of the pairs is balanced.
        func cost(_ p: UInt32) -> Int { (mask[Int(p & 0xff)] & mask[Int(p >> 8)]).nonzeroBitCount }
        for k in pairs.indices.dropFirst() {
            let pair = pairs[k], c = cost(pair)
            var at = k - 1
            while at >= 0 && cost(pairs[at]) < c { pairs[at + 1] = pairs[at]; at -= 1 }
            pairs[at + 1] = pair
        }
        // Minimum-degree ordering on the pair graph (lowest index on ties), with the fill each elimination adds.
        var adjacency = [UInt64](repeating: 0, count: nv), below = [UInt64](repeating: 0, count: nv)
        var inverse = [UInt32](repeating: 0, count: nv)
        for p in pairs {
            let a = Int(p & 0xff), b = Int(p >> 8)
            if a != b { adjacency[a] |= 1 << UInt64(b); adjacency[b] |= 1 << UInt64(a) }
        }
        var remaining: UInt64 = nv == 64 ? ~0 : (1 << UInt64(nv)) - 1
        for j in 0..<nv {
            var best = 0, bestDegree = Int.max
            for a in 0..<nv where (remaining >> UInt64(a)) & 1 != 0 {
                let degree = (adjacency[a] & remaining).nonzeroBitCount
                if degree < bestDegree { bestDegree = degree; best = a }
            }
            remaining &= ~(1 << UInt64(best))
            let neighbours = adjacency[best] & remaining
            below[j] = neighbours
            inverse[best] = UInt32(j)
            for a in 0..<nv where (neighbours >> UInt64(a)) & 1 != 0 { adjacency[a] |= neighbours & ~(1 << UInt64(a)) }
        }
        // Factor structure in elimination positions: column j has rows i > j where columnRows[j] bit i is set.
        let columnRows = (0..<nv).map { j -> UInt64 in
            (0..<nv).reduce(0) { rows, a in (below[j] >> UInt64(a)) & 1 != 0 ? rows | (1 << UInt64(inverse[a])) : rows }
        }
        var colStart: [UInt32] = [], cols: [UInt32] = [], rowStart: [UInt32] = [], rows: [UInt32] = []
        for j in 0..<nv {
            colStart.append(UInt32(cols.count))
            for i in (j + 1)..<max(j + 1, nv) where (columnRows[j] >> UInt64(i)) & 1 != 0 { cols.append(UInt32(i)) }
        }
        colStart.append(UInt32(cols.count))
        for i in 0..<nv {
            rowStart.append(UInt32(rows.count))
            for j in 0..<i where (columnRows[j] >> UInt64(i)) & 1 != 0 { rows.append(UInt32(j)) }
        }
        rowStart.append(UInt32(rows.count))
        let masks = mask.flatMap { [UInt32(truncatingIfNeeded: $0), UInt32(truncatingIfNeeded: $0 >> 32)] }
        var offset = 9
        var header: [UInt32] = [UInt32(pairs.count)]
        for block in [pairs, masks, inverse, colStart, cols, rowStart, rows] {
            header.append(UInt32(offset))
            offset += block.count
        }
        header.append(UInt32(cols.count))
        return header + pairs + masks + inverse + colStart + cols + rowStart + rows
    }

    /// Robot pose that matches the human reference (T-) pose: position-only solve from q = 0, used to derive
    /// the per-target rotation offsets.
    public func referencePose(human reference: [Transform]) throws -> (root: Transform, q: [Double]) {
        let goals = setup.goals(human: reference)
        let weights = setup.mapping.targets.map { t -> SIMD2<Float> in
            SIMD2(t.positionWeight > 0 ? Float(t.positionWeight) : 1, 0)
        }
        // Hold the goal for a while so the warm-started solve converges.
        let solved = try solve(goals: [Array(repeating: goals, count: 30)], fps: [30], weights: weights, iterations: 20)[0]
        return (solved.root.last!, solved.q.last!)
    }
}

extension RetargetSetup {
    /// Fills `rotationOffsets` so that in the reference pose every goal rotation equals the robot link rotation.
    public mutating func alignRotations(human reference: [Transform], robotRoot: Transform, robotQ: [Double]) {
        guard mapping.tposeOffsets else { return }
        let robotWorld = robot.forwardKinematics(root: robotRoot, q: robotQ)
        rotationOffsets = mapping.targets.indices.map { t in
            (reference[humanJoint[t]].rotation.conjugate * robotWorld[robotLink[t]].rotation).normalized
        }
    }
}
