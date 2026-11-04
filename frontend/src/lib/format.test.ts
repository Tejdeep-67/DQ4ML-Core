import { describe, expect, it } from "vitest";
import { fmt, fmtP, fmtPct, fmtSigned, recoveryText, severityText } from "./format";

describe("number formatting", () => {
  it("never invents a value for missing numbers", () => {
    expect(fmt(null)).toBe("—");
    expect(fmt(undefined)).toBe("—");
    expect(fmt(Number.NaN)).toBe("—");
    expect(fmtPct(null)).toBe("—");
    expect(fmtSigned(null)).toBe("—");
  });
  it("formats ordinary values", () => {
    expect(fmt(0.963057, 4)).toBe("0.9631");
    expect(fmtPct(88.0477)).toBe("88.0%");
    expect(fmtSigned(0.012, 3)).toBe("+0.012");
    expect(fmtSigned(-0.012, 3)).toBe("−0.012");
  });
  it("prints tiny p-values as a bound", () => {
    expect(fmtP(0.00001)).toBe("< 0.0001");
    expect(fmtP(0.0312)).toBe("0.0312");
  });
});

describe("labels", () => {
  it("describes severities per issue", () => {
    expect(severityText("missing", "medium", 0.1)).toBe("Medium · 10%");
    expect(severityText("imbalance", "high", 10)).toBe("High · 10:1 ratio");
    expect(severityText("outliers", "custom", 0.15)).toBe("15%");
  });
  it("maps every recovery status the engine can return", () => {
    for (const s of ["full", "exceeded_baseline", "partial", "none", "harmful", "no_degradation", "below_noise", "undefined"]) {
      expect(recoveryText(s).label).not.toBe(s);
    }
    expect(recoveryText("harmful").tone).toBe("bad");
    expect(recoveryText(null).label).toBe("Not defined");
  });
});
