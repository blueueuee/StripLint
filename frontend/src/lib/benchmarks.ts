/**
 * Exact deterministic 2x5 reference benchmarks from StripLint Technical Report v3
 * (pp. 10, 12-15, 25-27) and verified against tests/engine/test_audit_and_replay.py.
 */

export type DesignCode = "CG" | "CH" | "DG" | "CGJ" | "BEG";

export interface VerifiedDesignRow {
  code: DesignCode;
  label: string;
  packets: number;
  packetCells: readonly string[];
  rectOutgoing: number;
  rectJoint: number;
  connectedOutgoing: number;
  connectedJoint: number;
  connectedJointPct: string;
  connectedStockOutgoing: number;
  connectedStockJoint: number;
  pairs: number;
  singletons: number;
  outgoingLostVsCg: number;
  outgoingGainedVsCg: number;
  jointLostVsCg: number;
  jointGainedVsCg: number;
  acceptedUnderFloors: boolean;
  status: "baseline" | "accepted" | "rejected";
  decisionSummary: string;
  rejectionReason: string | null;
}

export const STRIP_2X5_TOTALS = {
  rows: 2,
  cols: 5,
  cells: 10,
  nonemptyMasks: 1023,
  rectangularEvents: 44,
  allConnectedEvents: 274,
  connectedStockEvents: 90,
  disconnectedStockEvents: 184,
  adjacentPairs: 13,
  singletons: 10,
  twoPacketJointCeiling: 90,
  twoPacketJointCeilingPct: "32.85%",
  replayBaselinePeakIncompleteUnits: 5,
  replayBaselineCompleteIssues: 2,
  replayBaselineTotalIssues: 4,
  replayBaselineJointSplits: 1,
  replayBaselineTotalSplits: 3,
  replayBaselineFirstStockFailureStep: 2,
} as const;

export const VERIFIED_DESIGNS: Record<DesignCode, VerifiedDesignRow> = {
  CG: {
    code: "CG",
    label: "2-Packet Baseline (C, G)",
    packets: 2,
    packetCells: ["C", "G"],
    rectOutgoing: 27,
    rectJoint: 19,
    connectedOutgoing: 247,
    connectedJoint: 48,
    connectedJointPct: "17.52%",
    connectedStockOutgoing: 69,
    connectedStockJoint: 48,
    pairs: 6,
    singletons: 2,
    outgoingLostVsCg: 0,
    outgoingGainedVsCg: 0,
    jointLostVsCg: 0,
    jointGainedVsCg: 0,
    acceptedUnderFloors: true,
    status: "baseline",
    decisionSummary: "Baseline (wins 2-packet tie-break across outgoing & pair floors)",
    rejectionReason: null,
  },
  CH: {
    code: "CH",
    label: "2-Packet Equal-Budget (C, H)",
    packets: 2,
    packetCells: ["C", "H"],
    rectOutgoing: 26,
    rectJoint: 18,
    connectedOutgoing: 248,
    connectedJoint: 50,
    connectedJointPct: "18.25%",
    connectedStockOutgoing: 70,
    connectedStockJoint: 50,
    pairs: 5,
    singletons: 2,
    outgoingLostVsCg: 7,
    outgoingGainedVsCg: 8,
    jointLostVsCg: 8,
    jointGainedVsCg: 10,
    acceptedUnderFloors: false,
    status: "rejected",
    decisionSummary: "Rejected under floors — pair coverage regresses (6/13 -> 5/13)",
    rejectionReason: "Pair coverage regresses from 6/13 to 5/13",
  },
  DG: {
    code: "DG",
    label: "2-Packet Equal-Budget (D, G)",
    packets: 2,
    packetCells: ["D", "G"],
    rectOutgoing: 27,
    rectJoint: 20,
    connectedOutgoing: 238,
    connectedJoint: 50,
    connectedJointPct: "18.25%",
    connectedStockOutgoing: 70,
    connectedStockJoint: 50,
    pairs: 6,
    singletons: 2,
    outgoingLostVsCg: 20,
    outgoingGainedVsCg: 11,
    jointLostVsCg: 8,
    jointGainedVsCg: 10,
    acceptedUnderFloors: false,
    status: "rejected",
    decisionSummary: "Rejected under floors — outgoing coverage regresses (247/274 -> 238/274)",
    rejectionReason: "Outgoing coverage regresses from 247/274 to 238/274",
  },
  CGJ: {
    code: "CGJ",
    label: "3-Packet Fixed-Site Optimal (C, G, J)",
    packets: 3,
    packetCells: ["C", "G", "J"],
    rectOutgoing: 32,
    rectJoint: 28,
    connectedOutgoing: 258,
    connectedJoint: 106,
    connectedJointPct: "38.69%",
    connectedStockOutgoing: 78,
    connectedStockJoint: 66,
    pairs: 8,
    singletons: 3,
    outgoingLostVsCg: 0,
    outgoingGainedVsCg: 11,
    jointLostVsCg: 0,
    jointGainedVsCg: 58,
    acceptedUnderFloors: true,
    status: "accepted",
    decisionSummary: "Best fixed-site 3-packet addition (0 lost, +11 outgoing, +58 joint)",
    rejectionReason: null,
  },
  BEG: {
    code: "BEG",
    label: "3-Packet Relocated Optimal (B, E, G)",
    packets: 3,
    packetCells: ["B", "E", "G"],
    rectOutgoing: 29,
    rectJoint: 25,
    connectedOutgoing: 250,
    connectedJoint: 114,
    connectedJointPct: "41.61%",
    connectedStockOutgoing: 78,
    connectedStockJoint: 66,
    pairs: 7,
    singletons: 3,
    outgoingLostVsCg: 10,
    outgoingGainedVsCg: 13,
    jointLostVsCg: 4,
    jointGainedVsCg: 70,
    acceptedUnderFloors: true,
    status: "accepted",
    decisionSummary:
      "Best relocated 3-packet layout under aggregate floors (10 out lost / 13 gained; 4 joint lost / 70 gained)",
    rejectionReason: null,
  },
};

export const DESIGN_ORDER: readonly DesignCode[] = ["CG", "CH", "DG", "CGJ", "BEG"] as const;

export const LEGAL_DISCLAIMER =
  "Engineering audit & decision-support prototype only — not regulatory approval, clinical advice, stability/seal assurance, or manufacturing pack release.";
