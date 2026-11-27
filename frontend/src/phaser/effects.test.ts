import { describe, expect, it, vi } from "vitest";

import { ActionType, Deed, Phase, RefKind } from "../lib/contract";
import type { Beat } from "./figures";
import type { FxHost } from "./effects";
import type { AgentToken } from "./types";

vi.mock("phaser", () => ({ default: {} }));

Object.assign(globalThis, { window: { devicePixelRatio: 2 } });

const { entityTransfersOf, physicalEffect, seizeEffect } = await import("./effects");
const { subjectPeopleIds } = await import("./staging");

// A game object that answers every builder call with itself.
function gameObject(x: number, y: number): Record<string, unknown> {
  const self: Record<string, unknown> = new Proxy({ x, y, visible: true } as Record<string, unknown>, {
    get: (target, key: string) => (key in target ? target[key] : () => self),
  });
  return self;
}

function token(x: number, y: number): AgentToken {
  return { container: { x, y }, sprite: { x: 0, y: 0 }, dir: "s" } as unknown as AgentToken;
}

function setup(markers: Record<string, { x: number; y: number }>) {
  const circles: { x: number; y: number }[] = [];
  const texts: { x: number; y: number }[] = [];
  const tokens = new Map([["doer", token(0, 0)], ["holder", token(100, 50)]]);
  const host = {
    add: {
      circle: (x: number, y: number) => { circles.push({ x, y }); return chain(); },
      rectangle: () => chain(),
      graphics: () => chain(),
      text: (x: number, y: number) => { texts.push({ x, y }); return chain(); },
    },
    tweens: { add: vi.fn() },
    pushEphemeral: vi.fn(),
    addCanceler: vi.fn(),
    removeCanceler: vi.fn(),
    delayP: () => Promise.resolve(),
    token: (id: string) => tokens.get(id),
    entityMarkers: new Map(Object.entries(markers).map(([id, p]) => [id, gameObject(p.x, p.y)])),
    bearing: () => "s",
    reface: vi.fn(),
  } as unknown as FxHost;
  return { host, circles, texts, doer: tokens.get("doer")! };
}

function chain(): unknown {
  const self: unknown = new Proxy({}, { get: () => () => self });
  return self;
}

describe("ground pickup", () => {
  it("pulls the gold ring inward and waits for it without drawing a flying glyph", async () => {
    const { host, circles, texts, doer } = setup({});
    let finish!: () => void;
    const delay = vi.spyOn(host, "delayP").mockImplementation(() => new Promise<void>((resolve) => { finish = resolve; }));
    const settled = vi.fn();
    const playback = seizeEffect(host, { x: 30, y: 40 }, doer).then(settled);
    expect(circles).toEqual([{ x: 30, y: 40 }]);
    expect(host.tweens.add).toHaveBeenCalledWith(expect.objectContaining({
      x: 0, y: -6, scale: 0.3, alpha: 0, duration: 480, ease: "Cubic.easeIn",
    }));
    expect(host.tweens.add).toHaveBeenCalledTimes(7);
    expect(texts).toEqual([]);
    expect(delay).toHaveBeenCalledWith(480);
    expect(settled).not.toHaveBeenCalled();
    finish();
    await playback;
    expect(settled).toHaveBeenCalledOnce();
  });
});

const seizeHeld = (succeeded: boolean | null): Beat => ({
  action_type: ActionType.physical,
  deed: Deed.seize,
  agent_id: "doer",
  initiator_id: "doer",
  location_id: "hall",
  phase: Phase.settled,
  target: {
    acts_on: [{ kind: RefKind.item, id: "edict" }],
    claims: [],
    reaches: [{ kind: RefKind.agent, id: "holder" }],
  },
  affected_entity_ids: succeeded ? ["edict"] : [],
  shared: succeeded === null ? null : { succeeded },
} as unknown as Beat);

describe("an act on a thing someone holds", () => {
  it("is about its holder: the doer turns toward and stands beside him", () => {
    expect(subjectPeopleIds(seizeHeld(true))).toEqual(["holder"]);
  });

  it("leaves held-item transfer effects to the entity player", () => {
    const { host, circles, texts, doer } = setup({});
    physicalEffect(host, doer, seizeHeld(true));
    expect(circles).toEqual([]);
    expect(texts).toEqual([]);
  });

  it("does not draw another pickup effect from a marker", () => {
    const { host, circles, doer } = setup({ edict: { x: 30, y: 40 } });
    physicalEffect(host, doer, seizeHeld(true));
    expect(circles).toEqual([]);
  });

  it("rings a failed snatch off the holder", () => {
    const { host, circles, doer } = setup({});
    physicalEffect(host, doer, seizeHeld(false));
    expect(circles).toContainEqual({ x: 100, y: 48 });
  });
});

const relinquish = (over: Partial<Beat> = {}): Beat => ({
  action_type: ActionType.physical,
  deed: Deed.relinquish,
  agent_id: "doer",
  initiator_id: "doer",
  location_id: "hall",
  phase: Phase.settled,
  target: {
    acts_on: [{ kind: RefKind.item, id: "note" }],
    claims: [],
    reaches: [{ kind: RefKind.agent, id: "holder" }],
  },
  affected_entity_ids: ["note"],
  shared: { succeeded: true },
  ...over,
} as unknown as Beat);

describe("a thing handed over", () => {
  it("provides endpoints even when the view does not show the item in its new hands", () => {
    const { host, texts, doer } = setup({});
    physicalEffect(host, doer, relinquish());
    expect(texts).toEqual([]);
    expect(entityTransfersOf(relinquish())).toEqual([{
      entity_id: "note", from_owner_id: "doer", to_owner_id: "holder", location_id: "hall",
    }]);
  });

  it("uses actual affected items for an onlooker without requiring the private verdict", () => {
    expect(entityTransfersOf(relinquish({ shared: null }))).toHaveLength(1);
    expect(entityTransfersOf(relinquish({ shared: null, affected_entity_ids: [] }))).toEqual([]);
  });

  it("normalizes held, NPC and ground endpoints to the same transfer shape", () => {
    expect(entityTransfersOf(seizeHeld(true))[0]).toMatchObject({ from_owner_id: "holder", to_owner_id: "doer" });
    const ground = { acts_on: [{ kind: RefKind.item, id: "note" }], claims: [], reaches: [] };
    expect(entityTransfersOf(relinquish({ target: ground }))[0]).toMatchObject({ from_owner_id: "doer", to_owner_id: null });
    expect(entityTransfersOf({ ...seizeHeld(true), target: ground })[0]).toMatchObject({ from_owner_id: null, to_owner_id: "doer" });
    expect(entityTransfersOf(relinquish({ target: {
      ...ground, reaches: [{ kind: RefKind.npc, id: "runner" }],
    } }))[0]).toMatchObject({ from_owner_id: "doer", to_owner_id: "runner" });
  });

  it.each([Phase.begin, Phase.ongoing_tick, Phase.interrupt])("does not transfer during %s", (phase) => {
    expect(entityTransfersOf(relinquish({ phase }))).toEqual([]);
  });

  it("ignores failed, unexecuted and other participants' copies of the same action", () => {
    expect(entityTransfersOf(seizeHeld(false))).toEqual([]);
    expect(entityTransfersOf({ ...seizeHeld(true), shared: { ...seizeHeld(true).shared!, succeeded: false } })).toEqual([]);
    expect(entityTransfersOf(relinquish({ not_executed: true }))).toEqual([]);
    expect(entityTransfersOf(relinquish({ agent_id: "holder" }))).toEqual([]);
    expect(entityTransfersOf(relinquish({ deed: Deed.operate }))).toEqual([]);
  });
});
