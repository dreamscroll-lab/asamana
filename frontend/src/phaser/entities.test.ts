import type Phaser from "phaser";
import { describe, expect, it, vi } from "vitest";

import type { PlacedEntity } from "../lib/step";
import type { EntityTransferView, NpcView } from "../types";
import type { Placed } from "../lib/step";
import type { EntityHost } from "./entities";

vi.mock("phaser", () => ({ default: {} }));
vi.mock("./effects", () => ({ flyThing: vi.fn(), flyThingBetween: vi.fn(), seizeEffect: vi.fn(), ITEM_GOLD: 0xd9a441 }));
vi.mock("./hud", () => ({ inkOn: vi.fn() }));

Object.assign(globalThis, { window: { devicePixelRatio: 2 } });
const { EntityLayer } = await import("./entities");
const { flyThing, flyThingBetween, seizeEffect } = await import("./effects");

function setup(entityType: string) {
  const floatNote = vi.fn();
  const host = {
    map: { rooms: new Map([["hall", { sx: 100, sy: 200 }]]) },
    floatNote,
    hideTip: vi.fn(),
    refreshCarried: vi.fn(),
    preparePickup: vi.fn().mockResolvedValue(undefined),
    layoutFixtures: vi.fn(),
    tweens: { add: vi.fn() },
  } as unknown as EntityHost;
  const layer = new EntityLayer(host);
  const marker = {
    x: 0, y: 0,
    destroy: vi.fn(),
    setData: vi.fn(),
    setVisible() { return this; },
    setScale() { return this; },
    setPosition(this: { x: number; y: number }, x: number, y: number) { this.x = x; this.y = y; return this; },
  } as unknown as Phaser.GameObjects.Container;
  layer.entityMarkers.set("letter", marker);
  layer.entitySlotOf.set("letter", { x: 420, y: 580, gx: 0, gy: 0 });
  vi.spyOn(layer, "layoutEntityLabel").mockImplementation(() => {});
  vi.spyOn(layer, "flashFixture").mockImplementation(() => {});
  const entity: PlacedEntity = {
    name: "Letter", entity_type: entityType, state: "sealed", description: "",
    is_public: true, created_step: 0, content: "", private: { content: "" },
    presence: "at_location", presence_ref: "hall",
  };
  return { layer, floatNote, entity, host };
}

describe("entity note positions", () => {
  it.each(["item", "landmark"])("anchors a deferred %s state change above its placed marker", (kind) => {
    const { layer, floatNote, entity } = setup(kind);
    layer.applyEntities(layer.beginStep({ letter: entity }, new Set(), new Set(), true));
    const held = layer.beginStep({ letter: { ...entity, state: "opened" } }, new Set(["letter"]), new Set(), false);
    layer.applyEntities(held);
    expect(floatNote).not.toHaveBeenCalled();

    layer.revealEntities(["letter"], new Set());

    expect(floatNote).toHaveBeenCalledExactlyOnceWith(420, 554, "Letter：sealed→opened", 0xd9a441);
  });

  it("anchors a newly revealed object above its placed marker", () => {
    const { layer, floatNote, entity } = setup("item");
    layer.applyEntities(layer.beginStep({ letter: entity }, new Set(["letter"]), new Set(["letter"]), false));
    expect(floatNote).not.toHaveBeenCalled();

    layer.revealEntities(["letter"], new Set(["letter"]));

    expect(floatNote).toHaveBeenCalledExactlyOnceWith(420, 554, "Letter 已出现", 0xe8c06a);
  });

  it("does not announce creation when a newly injected object is touched", () => {
    const { layer, floatNote, entity } = setup("item");
    const shown = layer.beginStep({ letter: { ...entity, created_step: 13 } }, new Set(["letter"]), new Set(), false);

    expect(shown.letter).toBeDefined();
    expect(layer.withheld.size).toBe(0);
    layer.applyEntities(shown);
    layer.revealWithheld();

    expect(floatNote).not.toHaveBeenCalled();
  });

  it("does not replay an arrival when the same creation beat is drawn again", () => {
    const { layer, floatNote, entity } = setup("item");
    for (let draw = 0; draw < 2; draw++) {
      layer.applyEntities(layer.beginStep({ letter: entity }, new Set(["letter"]), new Set(["letter"]), true));
      layer.revealEntities(["letter"], new Set(["letter"]));
    }

    expect(floatNote).toHaveBeenCalledTimes(1);
  });

  it("quietly reveals a product whose final state lands with a later unrelated deed", () => {
    const { layer, floatNote, entity } = setup("item");
    layer.applyEntities(layer.beginStep({ letter: entity }, new Set(["letter"]), new Set(["letter"]), false));

    layer.revealEntities(["letter"], new Set());

    expect(layer.withheld.size).toBe(0);
    expect(layer.effectiveEntities().letter).toEqual(entity);
    expect(floatNote).not.toHaveBeenCalled();
  });
});

describe("a cut holds nothing back against another step's view", () => {
  it("lands a changed thing at once: the last view shows another step", () => {
    const { layer, entity } = setup("item");
    layer.applyEntities(layer.beginStep({ letter: entity }, new Set(), new Set(), true));
    const opened = { ...entity, state: "opened" };
    const shown = layer.beginStep({ letter: opened }, new Set(["letter"]), new Set(), true);
    expect(layer.withheld.size).toBe(0);
    expect(shown.letter).toEqual(opened);
  });

  it("still holds back a thing made this step: absence is its known before-state", () => {
    const { layer, entity } = setup("item");
    const shown = layer.beginStep({ letter: entity }, new Set(["letter"]), new Set(["letter"]), true);
    expect([...layer.withheld]).toEqual(["letter"]);
    expect(shown.letter).toBeUndefined();
  });
});

describe("a thing changing hands", () => {
  function handing() {
    const { layer, entity } = setup("item");
    const tokens: Record<string, unknown> = {
      a: { container: { x: 10, y: 20 } },
      b: { container: { x: 70, y: 80 } },
    };
    Object.assign((layer as unknown as { host: object }).host, { token: (id: string) => tokens[id] });
    layer.entityMarkers.delete("letter"); // held things have no marker
    const held = (by: string): PlacedEntity => ({ ...entity, presence: "held", presence_ref: by });
    layer.applyEntities(layer.beginStep({ letter: held("a") }, new Set(), new Set(), true));
    vi.mocked(flyThing).mockClear();
    return { layer, held, tokens };
  }

  it("flies from the old holder to the new when no hand-off deed accounts for it", () => {
    const { layer, held, tokens } = handing();
    layer.applyEntities(layer.beginStep({ letter: held("b") }, new Set(), new Set(), false));
    expect(flyThing).toHaveBeenCalledExactlyOnceWith(expect.anything(), tokens.a, tokens.b);
  });

  it("leaves a thing a hand-off deed moved to that deed, so it never flies twice", () => {
    const { layer, held } = handing();
    layer.applyEntities(layer.beginStep({ letter: held("b") }, new Set(), new Set(), false, true, [], [{
      entity_id: "letter", from_owner_id: "a", to_owner_id: "b", location_id: "hall",
    }]));
    expect(flyThing).not.toHaveBeenCalled();
  });
});


describe("authoritative NPC entity transfers", () => {
  const transfer = (from: string | null, to: string | null, location = "hall"): EntityTransferView => ({
    index: 0,
    entity_id: "letter", name: "Letter", from_owner_id: from, to_owner_id: to,
    location_id: location, audience: null,
  });
  function npc(transfers: EntityTransferView[]): Placed<NpcView> {
    const indexed = transfers.map((t, index) => ({ ...t, index }));
    return { npc_id: "runner", location_id: "hall",
      public: { condition: "", displaced: false, carrying: {},
        entity_transfers: indexed.filter((t) => t.audience === null) },
      shared: { entity_transfers: indexed.filter((t) => t.audience !== null) },
      private: { outcome: "", ongoing: false, carrying: {} } };
  }
  function setupTransfer() {
    const result = setup("item");
    const tokens = { runner: { container: { x: 30, y: 40 } }, a: { container: { x: 60, y: 70 } } };
    Object.assign(result.host, { token: (id: keyof typeof tokens) => tokens[id] });
    vi.mocked(flyThing).mockClear();
    vi.mocked(flyThingBetween).mockClear();
    vi.mocked(seizeEffect).mockClear();
    return { ...result, tokens,
      held: (id: string): PlacedEntity => ({ ...result.entity, presence: "held", presence_ref: id }) };
  }

  it("defers ground pickup and its pocket until arrival, including first sighting", async () => {
    const { layer, held, tokens } = setupTransfer();
    const shown = layer.beginStep({ letter: held("runner") }, new Set(), new Set(), false, false,
      [npc([transfer(null, "runner")])]);
    expect(shown.letter.presence).toBe("at_location");
    layer.applyEntities(shown);
    expect(layer.carriedBy.has("runner")).toBe(false);
    expect(seizeEffect).not.toHaveBeenCalled();
    expect(flyThingBetween).not.toHaveBeenCalled();
    await layer.playNpcTransfers(["runner"], () => true);
    expect(seizeEffect).toHaveBeenCalledExactlyOnceWith(expect.anything(), expect.objectContaining({ x: 420, y: 580 }), tokens.runner);
    expect(flyThingBetween).not.toHaveBeenCalled();
    expect(layer.carriedBy.get("runner")?.[0].id).toBe("letter");
  });

  it("uses the same pickup ring for a character's physical transfer", async () => {
    const { layer, entity, held, tokens } = setupTransfer();
    layer.applyEntities(layer.beginStep({ letter: entity }, new Set(), new Set(), true));
    const pickup = transfer(null, "a");
    layer.applyEntities(layer.beginStep({ letter: held("a") }, new Set(["letter"]), new Set(), false, false, [], [pickup]));
    await layer.playEntityTransfers([pickup], () => true);
    expect(seizeEffect).toHaveBeenCalledExactlyOnceWith(expect.anything(), expect.objectContaining({ x: 420, y: 580 }), tokens.a);
    expect(flyThing).not.toHaveBeenCalled();
    expect(flyThingBetween).not.toHaveBeenCalled();
  });

  it("waits for pickup preparation before the ring and ownership change", async () => {
    const { layer, held, host } = setupTransfer();
    let arrive!: () => void;
    vi.mocked(host.preparePickup).mockImplementation(() => new Promise<void>((resolve) => { arrive = resolve; }));
    layer.applyEntities(layer.beginStep({ letter: held("runner") }, new Set(), new Set(), false, false,
      [npc([transfer(null, "runner")])]));
    const playback = layer.playNpcTransfers(["runner"], () => true);
    expect(host.preparePickup).toHaveBeenCalledWith(transfer(null, "runner"));
    expect(seizeEffect).not.toHaveBeenCalled();
    expect(layer.carriedBy.has("runner")).toBe(false);
    arrive();
    await playback;
    expect(seizeEffect).toHaveBeenCalledOnce();
    expect(layer.carriedBy.get("runner")?.[0].id).toBe("letter");
  });

  it("prepares each item's pickup after the preceding item has landed", async () => {
    const { layer, entity, held, host } = setupTransfer();
    layer.entityMarkers.set("key", { ...layer.entityMarkers.get("letter")! } as unknown as Phaser.GameObjects.Container);
    const first = transfer(null, "runner");
    const second = { ...transfer(null, "runner"), entity_id: "key" };
    const order: string[] = [];
    vi.mocked(host.preparePickup).mockImplementation(async (task) => {
      order.push(task.entity_id);
      if (task.entity_id === "key") expect(layer.carriedBy.get("runner")?.map((item) => item.id)).toEqual(["letter"]);
    });
    layer.applyEntities(layer.beginStep({ letter: held("runner"), key: { ...entity, presence: "held", presence_ref: "runner" } },
      new Set(), new Set(), false, false, [npc([first, second])]));
    await layer.playNpcTransfers(["runner"], () => true);
    expect(order).toEqual(["letter", "key"]);
    expect(seizeEffect).toHaveBeenCalledTimes(2);
  });

  it("does not land a pickup after its approach was superseded", async () => {
    const { layer, held, host } = setupTransfer();
    let arrive!: () => void;
    vi.mocked(host.preparePickup).mockImplementation(() => new Promise<void>((resolve) => { arrive = resolve; }));
    layer.applyEntities(layer.beginStep({ letter: held("runner") }, new Set(), new Set(), false, false,
      [npc([transfer(null, "runner")])]));
    const playback = layer.playNpcTransfers(["runner"], () => true);
    layer.applyEntities(layer.beginStep({ letter: held("a") }, new Set(), new Set(), true));
    arrive();
    await playback;
    expect(seizeEffect).not.toHaveBeenCalled();
    expect(layer.carriedBy.get("a")?.[0].id).toBe("letter");
    expect(layer.carriedBy.has("runner")).toBe(false);
  });

  it.each([true, false])("returns a first-seen NPC's item after arrival (whole world %s)", async (whole) => {
    const { layer, held, tokens } = setupTransfer();
    layer.entityMarkers.delete("letter");
    const shown = layer.beginStep({ letter: held("a") }, new Set(), new Set(), false, whole,
      [npc([transfer("runner", "a")])]);
    layer.applyEntities(shown);
    expect(layer.carriedBy.has("a")).toBe(false);
    expect(flyThing).not.toHaveBeenCalled();
    await layer.playNpcTransfers(["runner"], () => true);
    expect(flyThing).toHaveBeenCalledExactlyOnceWith(expect.anything(), tokens.runner, tokens.a);
    expect(layer.carriedBy.get("a")?.[0].id).toBe("letter");
  });

  it("animates a hidden transfer from its facts without fabricating a hidden pocket", async () => {
    const { layer, tokens } = setupTransfer();
    layer.entityMarkers.delete("letter");
    layer.applyEntities(layer.beginStep({}, new Set(), new Set(), false, false,
      [npc([{ ...transfer("a", "runner"), audience: ["a", "runner"] }])]));
    await layer.playNpcTransfers(["runner"], () => true);
    expect(flyThing).toHaveBeenCalledExactlyOnceWith(expect.anything(), tokens.a, tokens.runner);
    expect(layer.carriedBy.size).toBe(0);
    expect(layer.effectiveEntities()).toEqual({});
  });

  it("plays public and shared transfers in their saved mutation order", async () => {
    const { layer, held, tokens } = setupTransfer();
    layer.entityMarkers.delete("letter");
    const runner = npc([
      transfer("runner", "a"),
      { ...transfer("a", "runner"), audience: ["a", "runner"] },
      transfer("runner", "a"),
    ]);
    runner.public.entity_transfers.reverse();
    layer.applyEntities(layer.beginStep({ letter: held("a") }, new Set(), new Set(), false, false,
      [runner]));
    expect(layer.carriedBy.has("runner")).toBe(true);
    await layer.playNpcTransfers(["runner"], () => true);
    expect(flyThing).toHaveBeenNthCalledWith(1, expect.anything(), tokens.runner, tokens.a);
    expect(flyThing).toHaveBeenNthCalledWith(2, expect.anything(), tokens.a, tokens.runner);
    expect(flyThing).toHaveBeenNthCalledWith(3, expect.anything(), tokens.runner, tokens.a);
    expect(layer.carriedBy.has("a")).toBe(true);
  });

  it("does not reconstruct a hidden first-seen NPC pocket from the recipient's item", async () => {
    const { layer, held } = setupTransfer();
    layer.entityMarkers.delete("letter");
    layer.applyEntities(layer.beginStep({ letter: { ...held("a"), is_public: false } },
      new Set(), new Set(), false, false, [npc([transfer("runner", "a")])]));
    expect(layer.carriedBy.size).toBe(0);
    await layer.playNpcTransfers(["runner"], () => true);
    expect(layer.carriedBy.get("a")?.[0].id).toBe("letter");
    expect(layer.carriedBy.has("runner")).toBe(false);
  });

  it("drops an item at the recorded location after arrival", async () => {
    const { layer, entity, tokens } = setupTransfer();
    layer.entityMarkers.delete("letter");
    // Marker creation is presentation-only; retain the marker stub while testing the transition.
    vi.spyOn(layer, "applyEntities").mockImplementation(() => {});
    layer.beginStep({ letter: entity }, new Set(), new Set(), false, true,
      [npc([transfer("runner", null)])]);
    expect(layer.effectiveEntities().letter.presence).toBe("held");
    await layer.playNpcTransfers(["runner"], () => true);
    expect(flyThingBetween).toHaveBeenCalledExactlyOnceWith(expect.anything(), tokens.runner.container, { x: 100, y: 200 });
    expect(layer.effectiveEntities().letter.presence).toBe("at_location");
  });

  it("deduplicates only the physical handoff with matching endpoints", async () => {
    const { layer, held } = setupTransfer();
    layer.entityMarkers.delete("letter");
    const give = transfer("a", "runner");
    layer.applyEntities(layer.beginStep({ letter: held("a") }, new Set(), new Set(), false, true,
      [npc([give, transfer("runner", "a")])], [give]));
    expect(layer.carriedBy.has("a")).toBe(true);
    expect(layer.precedesNpcTransfers([give])).toBe(true);
    await layer.playEntityTransfers([give], () => true);
    expect(layer.carriedBy.has("runner")).toBe(true);
    await layer.playNpcTransfers(["runner"], () => true);
    expect(flyThing).toHaveBeenCalledTimes(2);
    expect(layer.carriedBy.has("a")).toBe(true);
  });

  it("uses the common player for an action without any NPC transfer facts", async () => {
    const { layer, held, tokens } = setupTransfer();
    layer.entityMarkers.delete("letter");
    const give = transfer("a", "runner");
    layer.applyEntities(layer.beginStep({ letter: held("runner") }, new Set(), new Set(), false, true, [], [give]));
    expect(layer.carriedBy.has("a")).toBe(true);
    await layer.playEntityTransfers([give], () => true);
    expect(flyThing).toHaveBeenCalledExactlyOnceWith(expect.anything(), tokens.a, tokens.runner);
    expect(layer.carriedBy.has("a")).toBe(false);
    expect(layer.carriedBy.get("runner")?.[0].id).toBe("letter");
  });

  it("lands a transfer without revealing a later deed's item state", async () => {
    const { layer, held } = setupTransfer();
    layer.entityMarkers.delete("letter");
    layer.applyEntities(layer.beginStep({ letter: held("a") }, new Set(), new Set(), true));
    const give = transfer("a", "runner");
    layer.applyEntities(layer.beginStep({ letter: { ...held("runner"), state: "opened" } },
      new Set(["letter"]), new Set(), false, true, [], [give]));
    await layer.playEntityTransfers([give], () => true);
    expect(layer.effectiveEntities().letter.presence_ref).toBe("runner");
    expect(layer.effectiveEntities().letter.state).toBe("sealed");
    layer.revealEntities(["letter"], new Set());
    expect(layer.effectiveEntities().letter.state).toBe("opened");
  });

  it("delegates an NPC arrival to the common player", async () => {
    const { layer, held } = setupTransfer();
    layer.entityMarkers.delete("letter");
    const give = transfer("runner", "a");
    layer.beginStep({ letter: held("a") }, new Set(), new Set(), false, true, [npc([give])]);
    const play = vi.spyOn(layer, "playEntityTransfers").mockResolvedValue(undefined);
    const current = () => true;
    await layer.playNpcTransfers(["runner"], current);
    expect(play).toHaveBeenCalledExactlyOnceWith([give], current);
  });

  it("does not write an old transfer after the scene is superseded", async () => {
    const { layer, held } = setupTransfer();
    layer.entityMarkers.delete("letter");
    const give = transfer("a", "runner");
    layer.applyEntities(layer.beginStep({ letter: held("runner") }, new Set(), new Set(), false, true, [], [give]));
    let finish = () => {};
    vi.mocked(flyThing).mockImplementationOnce(() => new Promise<void>((resolve) => { finish = resolve; }));
    const playback = layer.playEntityTransfers([give], () => true);
    layer.applyEntities(layer.beginStep({ letter: held("a") }, new Set(), new Set(), true));
    finish();
    await playback;
    expect(layer.carriedBy.has("runner")).toBe(false);
    expect(layer.carriedBy.get("a")?.[0].id).toBe("letter");
  });

  it.each([true, false])("does not animate cuts or a transfer outside the final NPC location (%s)", async (cut) => {
    const { layer, held } = setupTransfer();
    layer.entityMarkers.delete("letter");
    layer.applyEntities(layer.beginStep({ letter: held("a") }, new Set(), new Set(), cut, true,
      [npc([transfer("runner", "a", cut ? "hall" : "elsewhere")])]));
    await layer.playNpcTransfers(["runner"], () => true);
    expect(flyThing).not.toHaveBeenCalled();
    expect(layer.carriedBy.has("a")).toBe(true);
  });
});
