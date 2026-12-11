import { describe, expect, it, vi } from "vitest";
import type { BodyHost } from "./body";
import type { AgentToken } from "./types";
import type { Beat } from "./figures";
import { Deed, Phase, RefKind } from "../lib/contract";

vi.mock("phaser", () => ({ default: {} }));
vi.mock("./recolorPipeline", () => ({ RECOLOR_FX: "recolor", RecolorFX: class {} }));
Object.assign(globalThis, { window: { devicePixelRatio: 2 } });
const { BodyRig } = await import("./body");

describe("deed body language", () => {
  it("uses the same doer pose for a physical transfer and an action beat", () => {
    const body = new BodyRig({} as BodyHost);
    const hold = vi.spyOn(body, "holdPose").mockImplementation(() => {});
    vi.spyOn(body, "setShroud").mockImplementation(() => {});
    const character = {} as AgentToken;
    const npc = {} as AgentToken;
    body.playDeed(character, { deed: Deed.seize, phase: Phase.settled, shared: { succeeded: true } } as unknown as Beat, new Map());
    body.playDoerDeed(npc, Deed.seize, true);
    expect(hold.mock.calls).toEqual([[character, "hold", undefined], [npc, "hold", undefined]]);
  });

  it("preserves target reactions on an action beat", () => {
    const body = new BodyRig({} as BodyHost);
    const hold = vi.spyOn(body, "holdPose").mockImplementation(() => {});
    const swing = vi.spyOn(body, "swing").mockImplementation(() => {});
    vi.spyOn(body, "setShroud").mockImplementation(() => {});
    const doer = {} as AgentToken;
    const target = {} as AgentToken;
    body.playDeed(doer, { deed: Deed.strike, phase: Phase.settled, shared: { succeeded: true },
      target: { acts_on: [{ kind: RefKind.agent, id: "target" }], claims: [], reaches: [] } } as unknown as Beat, new Map([["target", target]]));
    expect(swing).toHaveBeenCalledWith(doer);
    expect(hold).toHaveBeenCalledWith(target, "hurt");
  });
});
