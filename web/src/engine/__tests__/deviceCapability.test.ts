import { describe, expect, it } from "vitest";
import { classifyDeviceCapability } from "../deviceCapability.ts";

describe("deviceCapability", () => {
  it("recommends Lite Ridge tier when saveData is true", () => {
    const report = classifyDeviceCapability({
      deviceMemoryGb: 8,
      hardwareConcurrency: 8,
      hasWasm: true,
      hasWebGpu: true,
      saveData: true,
      effectiveType: "4g",
    });
    expect(report.recommendedTier).toBe("ridge");
    expect(report.canRunOnnx).toBe(true);
    expect(report.summary).toContain("Save-Data");
  });

  it("recommends Lite Ridge tier when deviceMemory < 2 GB or slow network", () => {
    const lowMem = classifyDeviceCapability({
      deviceMemoryGb: 1,
      hardwareConcurrency: 2,
      hasWasm: true,
      hasWebGpu: false,
      saveData: false,
      effectiveType: "4g",
    });
    expect(lowMem.recommendedTier).toBe("ridge");

    const slow = classifyDeviceCapability({
      deviceMemoryGb: 4,
      hardwareConcurrency: 4,
      hasWasm: true,
      hasWebGpu: false,
      saveData: false,
      effectiveType: "2g",
    });
    expect(slow.recommendedTier).toBe("ridge");
  });

  it("recommends Standard LightGBM winner on typical devices and gates ONNX on WASM", () => {
    const standard = classifyDeviceCapability({
      deviceMemoryGb: 8,
      hardwareConcurrency: 8,
      hasWasm: true,
      hasWebGpu: true,
      saveData: false,
      effectiveType: "4g",
    });
    expect(standard.recommendedTier).toBe("lightgbm");
    expect(standard.canRunOnnx).toBe(true);

    const noWasm = classifyDeviceCapability({
      deviceMemoryGb: 8,
      hardwareConcurrency: 8,
      hasWasm: false,
      hasWebGpu: false,
      saveData: false,
      effectiveType: "4g",
    });
    expect(noWasm.recommendedTier).toBe("lightgbm");
    expect(noWasm.canRunOnnx).toBe(false);
  });
});
