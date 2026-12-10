/**
 * THE THINGS: what stands in the world that is not a person. How each is drawn, where it
 * stands, its badge, and the beat it plays when it changes. Also the ledger of WHO HOLDS WHAT:
 * an item's `presence` is a place or a pair of hands, and a pocket is that ledger read back.
 *
 * WITHHOLDING: a step reports the world AFTER the step, so applied up front every consequence
 * shows before its cause. A change some deed this step causes is HELD: layout and markers get a
 * doctored snapshot (`effectiveEntities`) and the beat releases it as it lands (`revealEntities`).
 */

import Phaser from "phaser";

import type { NpcView } from "../types";
import type { Placed, PlacedEntity } from "../lib/step";
import { type EntityTransfer, type FxHost, ITEM_GOLD, flyThing, flyThingBetween, seizeEffect } from "./effects";
import { inkOn } from "./hud";
import { mix, shade } from "../lib/color";
import { type CarriedItem, FONT, TEXT_RES, drawPlate } from "./types";
import type { WorldMap } from "./worldMap";

// The landmark's stone: ONE base color per tier that `shade()` lights into faces.
const STONE = 0x6b7185;         // footing
const STONE_MID = 0x7d8497;     // shaft
const STONE_CAP = 0x9aa2b6;     // cap: lightest, it catches the most sky
const STONE_EDGE = 0x2b2f3a;
const LANDMARK_ACCENT = 0x8f9bb0;
const HALO_FLASH = 0.5;         // one-shot peak when a landmark's state changes

function sameTransfer(a: EntityTransfer, b: EntityTransfer): boolean {
  return a.entity_id === b.entity_id && a.from_owner_id === b.from_owner_id
    && a.to_owner_id === b.to_owner_id && a.location_id === b.location_id;
}

/**
 * Did anything the map DRAWS about this thing change? Only the fields markers read: a change
 * elsewhere would withhold a beat for nothing visible. A new thing has changed: it appears; so
 * has a thing gone from the table: it was destroyed.
 */
function entityChanged(prev: PlacedEntity | undefined, next: PlacedEntity | undefined): boolean {
  if (!prev || !next) return prev !== next;
  return (
    prev.presence !== next.presence ||
    prev.presence_ref !== next.presence_ref ||
    prev.name !== next.name ||
    prev.state !== next.state
  );
}

/**
 * The slice of the scene a thing needs. Deliberately not the HUD itself: callbacks keep this
 * module from drawing whatever it likes over the map.
 */
export interface EntityHost extends FxHost {
  readonly map: WorldMap;
  /** Approach the ground item, face it and perform the receiving body's pickup gesture. */
  preparePickup(transfer: EntityTransfer): Promise<void>;
  /** Deal this step's things onto the ground their rooms can spare. */
  layoutFixtures(entities: Record<string, PlacedEntity>): void;
  /** Announce a change where it happened: a thing wrecked, a state turned. */
  floatNote(x: number, y: number, text: string, accent: number): void;
  /** What people carry has changed; every pouch handle and open pocket is stale. */
  refreshCarried(): void;
  /** The hover card over a thing: one card on the map at a time, shared with the NPCs'. */
  showEntityTip(x: number, y: number, entity: PlacedEntity): void;
  hideTip(): void;
}

export class EntityLayer {
  /** Who is holding what, by agent id, rebuilt every step. Written here; the pockets only read it. */
  readonly carriedBy = new Map<string, CarriedItem[]>();

  /** By entity id. Public: effects (joltNearbyEntities) and the staging read them. */
  readonly entityMarkers = new Map<string, Phaser.GameObjects.Container>();

  /** Where each thing was dealt this step. Written by the STAGING, read here to place markers. */
  readonly entitySlotOf = new Map<string, { x: number; y: number; gx: number; gy: number }>();
  /** The snapshot the markers are currently DRAWN from, not the one the step reported. */
  private lastEntityStates: Record<string, PlacedEntity> = {};
  private stepEntities: Record<string, PlacedEntity> = {};
  /** Things whose reported change is being held back until its cause plays. */
  private withheldEntities = new Set<string>();
  /**
   * Things some deed this step BROUGHT INTO THE WORLD; they get one arrival when their beat lands.
   *
   * Only explicit creations get an arrival; a first sighting or an injected item touched by a
   * deed proves no creation. Deleted as drawn, so a re-run does not replay the arrival.
   */
  private bornEntities = new Set<string>();
  /**
   * This step does not follow the one drawn (a jump or a scrub back), so a thing missing from its
   * table may simply not exist yet: it leaves without the "destroyed" note.
   */
  private cut = false;
  // Things a deed this step names. In a viewer's partial step, only these can have been
  // destroyed; anything else missing from it is just out of sight.
  private caused: Set<string> = new Set();
  // Whether the step in hand is the whole world (see lib/viewer isWholeWorld).
  private wholeWorld = true;
  private npcTransfers = new Map<string, EntityTransfer[]>();
  private pendingTransfers: EntityTransfer[] = [];
  private transferGeneration = 0;
  private transferBefore = new Map<string, PlacedEntity | undefined>();
  private transferred = new Set<string>();

  /** Which things are still holding a change back; read by the beat scheduler. */
  get withheld(): ReadonlySet<string> {
    return this.withheldEntities;
  }

  constructor(private host: EntityHost) {}

  /**
   * Take this step's report, hold back every change a deed this step will cause, and return the
   * doctored view downstream works from. The decision stays here: the caller knows which things
   * the deeds name, this layer knows which would visibly change, and neither half is the test.
   */
  beginStep(
    entities: Record<string, PlacedEntity>, causedIds: Set<string>, createdIds: Set<string>,
    cut: boolean, wholeWorld = true, npcs: readonly Placed<NpcView>[] = [],
    physicalTransfers: readonly EntityTransfer[] = [],
  ): Record<string, PlacedEntity> {
    this.stepEntities = entities;
    this.transferGeneration++;
    this.npcTransfers = new Map();
    this.transferBefore.clear();
    const transferLists = npcs.map((npc) => ({
      npc,
      transfers: [...npc.public.entity_transfers, ...npc.shared.entity_transfers]
        .sort((a, b) => a.index - b.index),
    }));
    this.transferred = new Set([
      ...physicalTransfers, ...transferLists.flatMap(({ transfers }) => transfers),
    ].map((t) => t.entity_id));
    if (!cut) for (const { npc, transfers } of transferLists) {
      const pending = transfers.filter((t) => t.location_id === npc.location_id
        && !physicalTransfers.some((physical) => sameTransfer(physical, t)));
      if (pending.length) this.npcTransfers.set(npc.npc_id, pending);
    }
    this.pendingTransfers = cut ? [] : [...physicalTransfers, ...[...this.npcTransfers.values()].flat()];
    for (const first of this.pendingTransfers) {
      if (this.transferBefore.has(first.entity_id)) continue;
      // Endpoint facts reconstruct placement, never a hidden item's contents or existence.
      const previous = this.lastEntityStates[first.entity_id];
      const visible = previous ?? entities[first.entity_id];
      const knownBefore = visible && (visible.is_public !== false
        || (previous?.presence === "held" && previous.presence_ref === first.from_owner_id));
      this.transferBefore.set(first.entity_id, knownBefore ? {
        ...visible, presence: first.from_owner_id ? "held" : "at_location",
        presence_ref: first.from_owner_id ?? first.location_id,
      } : undefined);
    }
    this.cut = cut;
    this.caused = causedIds;
    this.wholeWorld = wholeWorld;
    // Things this step's table dropped count too: a destroyed thing must keep standing until the
    // blow that breaks it lands.
    const ids = new Set([...Object.keys(entities), ...Object.keys(this.lastEntityStates)]);
    this.withheldEntities = new Set(
      [...ids].filter(
        (eid) => {
          const last = this.lastEntityStates[eid];
          if (!causedIds.has(eid) || !entityChanged(last, entities[eid])) return false;
          // The previous view is this step's before-state only when this isn't a cut; on a cut it
          // shows another step. Without it, only a creation has a known before-state (absence).
          // A first-seen item changed this step has no reconstructable initial placement.
          const created = createdIds.has(eid);
          return cut ? created && !last : !!last || created;
        },
      ),
    );
    this.bornEntities = new Set(
      Object.keys(entities).filter((eid) => createdIds.has(eid) && !this.lastEntityStates[eid]),
    );
    return this.effectiveEntities();
  }

  /** Land every change whose causing beat never played (focus-gated out, say). */
  revealWithheld(): void {
    const pendingTransfers = this.transferBefore.size > 0;
    const withheld = this.withheldEntities.size > 0;
    this.transferBefore.clear();
    this.npcTransfers.clear();
    this.pendingTransfers = [];
    this.revealEntities([...this.withheldEntities], new Set());
    if (pendingTransfers && !withheld) {
      this.host.layoutFixtures(this.stepEntities);
      this.applyEntities(this.stepEntities);
    }
  }

  // Float the loss and remove the marker: the one place the instant path, the deferred path
  // (playTrack) and the safety net all say goodbye. A destroyed thing never keeps its marker
  // across steps, so a marker present here is always a fresh loss.
  destroyEntityMarker(eid: string, name: string): void {
    const marker = this.entityMarkers.get(eid);
    if (!marker) return;
    this.host.floatNote(marker.x, marker.y - 20, `${name} 已损毁`, 0xc65f4e);
    marker.destroy();
    this.entityMarkers.delete(eid);
  }

  /**
   * The world as the map should DRAW it right now: this step's report, with every
   * withheld entity rolled back to what is already on screen (or absent entirely, for
   * one that only appears this step).
   *
   * The withholding lives here, in one place, rather than as a flag threaded through
   * the marker code — which is what keeps it general. applyEntities and everything under
   * it work on whatever map they are handed and never learn that a change is pending, so
   * presence, holder, position and state all defer through the same path, and revealing
   * a change is just handing over a map with one more truth in it.
   */
  effectiveEntities(): Record<string, PlacedEntity> {
    if (!this.withheldEntities.size && !this.transferBefore.size) return this.stepEntities;
    const out = { ...this.stepEntities };
    for (const eid of this.withheldEntities) {
      const shown = this.lastEntityStates[eid];
      if (shown) out[eid] = shown;
      else delete out[eid];
    }
    for (const [eid, shown] of this.transferBefore) {
      if (shown) out[eid] = shown;
      else delete out[eid];
    }
    return out;
  }

  private async animateEntityTransfer(t: EntityTransfer): Promise<void> {
    const from = t.from_owner_id ? this.host.token(t.from_owner_id) : undefined;
    const to = t.to_owner_id ? this.host.token(t.to_owner_id) : undefined;
    const ground = !t.from_owner_id
      ? this.entityMarkers.get(t.entity_id) ?? this.entitySlotOf.get(t.entity_id)
        ?? this.host.map.rooms.get(t.location_id)
      : this.host.map.rooms.get(t.location_id);
    const groundPoint = ground && ("sx" in ground ? { x: ground.sx, y: ground.sy } : ground);
    if (from && to) await flyThing(this.host, from, to);
    else if (!t.from_owner_id && groundPoint && to) {
      await seizeEffect(this.host, groundPoint, to);
    } else if (!t.to_owner_id && from && groundPoint) {
      await flyThingBetween(this.host, from.container, groundPoint);
    }
  }

  async playEntityTransfers(
    transfers: readonly EntityTransfer[], current: () => boolean, onPickupReady?: () => void,
  ): Promise<void> {
    const generation = this.transferGeneration;
    for (const t of transfers) {
      if (!current() || generation !== this.transferGeneration) return;
      const index = this.pendingTransfers.findIndex((pending) => sameTransfer(pending, t));
      if (index < 0) continue;
      const pending = this.pendingTransfers[index];
      if (!t.from_owner_id && t.to_owner_id) {
        await this.host.preparePickup(t);
        if (!current() || generation !== this.transferGeneration) return;
        onPickupReady?.();
        onPickupReady = undefined;
      }
      await this.animateEntityTransfer(t);
      if (!current() || generation !== this.transferGeneration) return;
      const remainingIndex = this.pendingTransfers.indexOf(pending);
      if (remainingIndex < 0) continue;
      this.pendingTransfers.splice(remainingIndex, 1);
      if (this.pendingTransfers.some((pending) => pending.entity_id === t.entity_id)
        || this.withheldEntities.has(t.entity_id)) {
        const reported = this.stepEntities[t.entity_id];
        const visible = this.lastEntityStates[t.entity_id] ?? reported;
        const knownAfter = reported && (reported.is_public !== false
          || (reported.presence === "held" && reported.presence_ref === t.to_owner_id));
        this.transferBefore.set(t.entity_id, knownAfter ? {
          ...visible, presence: t.to_owner_id ? "held" : "at_location",
          presence_ref: t.to_owner_id ?? t.location_id,
        } : undefined);
      } else {
        this.transferBefore.delete(t.entity_id);
      }
      const shown = this.effectiveEntities();
      this.host.layoutFixtures(shown);
      this.applyEntities(shown);
    }
  }

  precedesNpcTransfers(transfers: readonly EntityTransfer[]): boolean {
    return transfers.some((transfer) => [...this.npcTransfers.values()].some((pending) =>
      pending.some((next) => next.entity_id === transfer.entity_id
        && next.from_owner_id === transfer.to_owner_id)));
  }

  async playNpcTransfers(npcIds: readonly string[], current: () => boolean): Promise<void> {
    const queue = this.npcTransfers;
    for (const npcId of npcIds) {
      await this.playEntityTransfers(queue.get(npcId) ?? [], current);
      if (!current() || queue !== this.npcTransfers) return;
      queue.delete(npcId);
    }
  }

  /**
   * Land withheld changes — the deed that causes them has played (or never will).
   *
   * Re-runs the fixture layout as well as the markers: a thing SET DOWN this step was
   * "held" in the withheld view and so was given no ground, and without a fresh pass it
   * would appear at its room's bare anchor. layoutFixtures is a pure function of rooms and
   * ids — it does not consult who is standing where — so re-running it mid-step is safe,
   * and re-seating a room's other fixtures by one cell is the same shuffle they already do
   * whenever a thing enters or leaves that room between steps.
   */
  revealEntities(eids: string[], createdByBeat: ReadonlySet<string>): void {
    let any = false;
    for (const eid of eids) {
      if (!this.withheldEntities.delete(eid)) continue;
      if (!this.pendingTransfers.some((pending) => pending.entity_id === eid)) this.transferBefore.delete(eid);
      any = true;
      // A later deed may change a new item again; its final placement cannot reconstruct
      // the creation scene. Reveal it quietly rather than attribute birth to that later deed.
      if (!createdByBeat.has(eid)) this.bornEntities.delete(eid);
    }
    if (!any) return;
    const shown = this.effectiveEntities();
    this.host.layoutFixtures(shown);
    this.applyEntities(shown);
  }

  applyEntities(entities: Record<string, PlacedEntity>): void {
    // Runs before lastEntityStates is overwritten, so this still reads what was drawn before.
    const prevOf = (eid: string): PlacedEntity | undefined => this.lastEntityStates[eid];
    const items = new Map<string, [string, PlacedEntity][]>();
    const landmarks = new Map<string, [string, PlacedEntity][]>();
    // The card is free-standing, and pointerout never fires on a destroyed object.
    this.host.hideTip();
    this.carriedBy.clear();
    // Gone from the table: destroyed, on a step that follows the last one drawn. Only a thing
    // that has a marker gets a goodbye. In a viewer's step absence proves nothing, so only a
    // thing a deed names is mourned; the rest just leave the view.
    for (const [eid, e] of Object.entries(this.lastEntityStates)) {
      if (eid in entities) continue;
      if (this.cut || this.transferred.has(eid) || (!this.wholeWorld && !this.caused.has(eid))) {
        this.entityMarkers.get(eid)?.destroy();
        this.entityMarkers.delete(eid);
      } else {
        this.destroyEntityMarker(eid, e.name);
      }
    }
    for (const [eid, e] of Object.entries(entities)) {
      if (e.presence === "held") {
        // Held items leave the map for the holder's pocket (carriedBy); a marker would only
        // stack on his token. Destroyed, not hidden: a marker exists iff the thing is in the world.
        this.entityMarkers.get(eid)?.destroy();
        this.entityMarkers.delete(eid);
        const holderId = e.presence_ref;
        // Snapshot-only changes have no causing beat, so they enter the same player immediately.
        const wasHeldBy = prevOf(eid)?.presence === "held" ? prevOf(eid)?.presence_ref : "";
        if (holderId && wasHeldBy && wasHeldBy !== holderId && !this.transferred.has(eid) && !this.cut) {
          const transfer: EntityTransfer = {
            entity_id: eid, from_owner_id: wasHeldBy, to_owner_id: holderId,
            location_id: this.host.token(holderId)?.locationId ?? "",
          };
          const generation = this.transferGeneration;
          this.transferred.add(eid);
          this.pendingTransfers.push(transfer);
          void this.playEntityTransfers([transfer], () => generation === this.transferGeneration);
        }
        if (holderId) {
          this.carriedBy.set(holderId, [
            ...(this.carriedBy.get(holderId) ?? []),
            {
              id: eid, name: e.name, state: e.state ?? "", concealed: e.is_public === false,
              description: e.description ?? "", content: e.private.content,
            },
          ]);
          // Made and kept: never on the ground, so announce it at his token (the pocket panel
          // is usually shut).
          if (this.bornEntities.delete(eid)) this.noteAtHolder(holderId, `${e.name} 已入手`);
        }
        continue;
      }
      const locId = e.presence_ref;
      if (!locId) continue;
      const bucket = e.entity_type === "landmark" ? landmarks : items;
      const list = bucket.get(locId) ?? [];
      list.push([eid, e]);
      bucket.set(locId, list);
    }
    // Both forms stand where layoutFixtures put them; a room with no reachable ground falls back
    // to its anchor. Branches on entity_type only, never on free-form `state`/`name` (Rule 7);
    // an unrecognized type gets the item form.
    for (const [bucket, make] of [
      [items, (eid: string) => this.makeItemMarker(eid)],
      [landmarks, (eid: string) => this.makeLandmarkMarker(eid)],
    ] as const) {
      for (const [locId, list] of bucket) {
        const room = this.host.map.rooms.get(locId);
        if (!room) continue;
        for (const [eid, e] of list) {
          const at = this.entitySlotOf.get(eid) ?? { x: room.sx, y: room.sy + 8 };
          // Restore scale: an arrival tween (playArrival) cut off mid-way would otherwise leave
          // the marker permanently shrunk.
          const marker = this.entityMarkers.get(eid) ?? make(eid);
          marker.setData("entityKind", e.entity_type);
          marker.setVisible(true).setPosition(at.x, at.y).setScale(1);
          this.refreshEntityMarker(marker, eid, e);
          if (this.bornEntities.delete(eid)) this.playArrival(marker, e.name);
        }
      }
    }
    // What the map now SHOWS (doctored while withheld), so the state-change note fires on reveal.
    this.lastEntityStates = { ...entities };
    // Whoever rebuilds carriedBy pushes it to the view: a mid-step reveal skips applyFocus.
    this.host.refreshCarried();
  }

  // ---- the two fixture forms ------------------------------------------------
  //
  // ONE marker set serves every world, so neither form depicts a KIND of object, and neither
  // branches on free-form `state`/`name` (Rule 7). Both are iso solids lit through `shade()` on
  // the map's one light direction, like buildings and tokens, so they belong to the world.
  //
  //           | form                    | animation                   | temperature
  //   item    | lifted 4-point star     | glow breathes, always       | warm gold
  //   landmark| three stacked iso tiers | still; flashes on a state turn | cool stone

  // One iso box: a 2:1 diamond top at `topY`, extruded down to `baseY`, lit from one base color.
  isoBox(
    g: Phaser.GameObjects.Graphics,
    cx: number, w: number, h: number, topY: number, baseY: number,
    base: number, edge: number,
  ): void {
    const top = [
      { x: cx, y: topY - h }, { x: cx + w, y: topY },
      { x: cx, y: topY + h }, { x: cx - w, y: topY },
    ];
    // West face darkest, east face mid, top lightest: one light direction for the whole map.
    g.fillStyle(shade(base, 0.62), 1).fillPoints(
      [{ x: cx - w, y: topY }, { x: cx, y: topY + h }, { x: cx, y: baseY + h }, { x: cx - w, y: baseY }], true,
    );
    g.fillStyle(shade(base, 0.82), 1).fillPoints(
      [{ x: cx, y: topY + h }, { x: cx + w, y: topY }, { x: cx + w, y: baseY }, { x: cx, y: baseY + h }], true,
    );
    g.fillStyle(base, 1).fillPoints(top, true);
    g.lineStyle(1.1, edge, 0.85).strokePoints(top, true);
  }

  // A lifted gold gem with a breathing glow. Items are sparse plot props, so all of them pulse:
  // which one matters is a narrative call the renderer cannot make theme-neutrally.
  makeItemMarker(eid: string): Phaser.GameObjects.Container {
    const shadow = this.host.add.ellipse(0, 7, 16, 8, 0x000000, 0.28);
    const glow = this.host.add.star(0, -3, 4, 7, 16, 0xffd97a).setAlpha(0.16);
    const pulse = this.host.tweens.add({
      targets: glow,
      alpha: { from: 0.1, to: 0.34 },
      scale: { from: 0.82, to: 1.14 },
      duration: 1200, yoyo: true, repeat: -1, ease: "Sine.easeInOut",
    });
    // Phaser doesn't drop a tween when its target is destroyed, and this one repeats forever.
    // Hooking DESTROY covers every removal path.
    glow.once(Phaser.GameObjects.Events.DESTROY, () => pulse.remove());
    const icon = this.host.add.star(0, -3, 4, 5, 11, ITEM_GOLD).setStrokeStyle(1.5, 0x0a0e1a);
    return this.mountEntityMarker(eid, [shadow, glow, icon], 16, 0xe8c06a, new Phaser.Geom.Circle(0, 0, 16));
  }

  // A LANDMARK (gate, shrine, notice board): fixed room fabric, so BUILT as footing, shaft and
  // overhanging cap. One block reads as a boulder; the overhang says "someone made this".
  // Taller, wider and cooler than an item so the two forms differ at a glance. No animation.
  makeLandmarkMarker(eid: string): Phaser.GameObjects.Container {
    // Resting alpha 0: the halo exists only so a state change can flash (flashFixture).
    const halo = this.host.add.graphics({ x: 0, y: -0.8 });
    halo.fillStyle(LANDMARK_ACCENT, 1).fillPoints(
      [{ x: 0, y: -8.8 }, { x: 17.6, y: 0 }, { x: 0, y: 8.8 }, { x: -17.6, y: 0 }], true,
    );
    halo.setAlpha(0);
    const g = this.host.add.graphics();
    g.fillStyle(0x000000, 0.3).fillEllipse(0, 1.6, 27.2, 13.6);
    this.isoBox(g, 0, 12, 6, -2.4, 1.6, STONE, STONE_EDGE);
    this.isoBox(g, 0, 7.6, 3.8, -13.6, -3.2, STONE_MID, STONE_EDGE);
    this.isoBox(g, 0, 10.4, 5.2, -19.2, -14.4, STONE_CAP, STONE_EDGE); // overhangs the shaft
    const marker = this.mountEntityMarker(eid, [halo, g], 21, LANDMARK_ACCENT, new Phaser.Geom.Circle(0, -9.6, 16));
    marker.setData("halo", halo).setData("haloRest", 0);
    return marker;
  }

  // Shared plumbing for both forms: plate, name and state badge (laid out by layoutEntityLabel).
  // `accent` fills the badge and tints the plate's border.
  mountEntityMarker(
    eid: string,
    parts: Phaser.GameObjects.GameObject[],
    labelY: number,
    accent: number,
    hit: Phaser.Geom.Circle,
  ): Phaser.GameObjects.Container {
    const font = { fontFamily: FONT };
    const plate = this.host.add.graphics();
    const name = this.host.add
      .text(0, labelY, "", { ...font, fontSize: "13px", color: "#f2efe4" })
      .setOrigin(0, 0.5)
      .setResolution(TEXT_RES);
    const state = this.host.add
      .text(0, labelY, "", { ...font, fontSize: "11px", fontStyle: "bold", color: inkOn(accent) })
      .setOrigin(0, 0.5)
      .setResolution(TEXT_RES);
    const marker = this.host.add.container(0, 0, [...parts, plate, name, state]).setDepth(8);
    marker.setData("plate", plate);
    marker.setData("nameText", name);
    marker.setData("stateText", state);
    marker.setData("accent", accent);
    marker.setData("labelY", labelY);
    // Interactive for the hover card; clicks on things select nothing (see handleClick).
    marker.setInteractive(hit, Phaser.Geom.Circle.Contains);
    marker.setData("entityId", eid);
    // Read what the map SHOWS, not the report: a withheld change must not leak into the card.
    marker.on("pointerover", () => {
      const e = this.lastEntityStates[eid];
      // Above the hit circle, so the upward-growing card never buries the name plate.
      if (e) this.host.showEntityTip(marker.x, marker.y + hit.y - hit.radius, e);
    });
    marker.on("pointerout", () => this.host.hideTip());
    this.entityMarkers.set(eid, marker);
    return marker;
  }

  // Name on a dark plate, state on its own accent BADGE (the narratively loaded half). Never
  // colored by what the state means: the vocabulary is the theme's (Rule 7).
  layoutEntityLabel(marker: Phaser.GameObjects.Container, name: string, state: string): void {
    const plate = marker.getData("plate") as Phaser.GameObjects.Graphics;
    const nameText = marker.getData("nameText") as Phaser.GameObjects.Text;
    const stateText = marker.getData("stateText") as Phaser.GameObjects.Text;
    const accent = marker.getData("accent") as number;
    const labelY = marker.getData("labelY") as number;

    nameText.setText(name);
    stateText.setText(state);
    const hasState = state.trim().length > 0;
    const padX = 5, gap = 6, plPad = 5;
    const nameW = nameText.width;
    const badgeW = hasState ? stateText.width + padX * 2 : 0;
    const total = nameW + (hasState ? gap + badgeW : 0);
    const h = Math.max(nameText.height, stateText.height) + 2;
    const x0 = -total / 2;

    plate.clear();
    drawPlate(plate, x0 - plPad, labelY - h / 2 - 2, total + plPad * 2, h + 4, 0x12131c, mix(0x12131c, accent, 0.5));
    nameText.setPosition(x0, labelY);
    if (hasState) {
      const badgeX = x0 + nameW + gap;
      plate.fillStyle(accent, 1);
      plate.fillRoundedRect(badgeX, labelY - h / 2, badgeW, h, 4);
      stateText.setColor(inkOn(accent)).setPosition(badgeX + padX, labelY).setVisible(true);
    } else {
      stateText.setVisible(false);
    }
  }

  refreshEntityMarker(
    marker: Phaser.GameObjects.Container,
    eid: string,
    e: PlacedEntity,
  ): void {
    this.layoutEntityLabel(marker, e.name, e.state);
    const prev = this.lastEntityStates[eid];
    if (prev && prev.state !== e.state) {
      this.host.floatNote(marker.x, marker.y - 26, `${e.name}：${prev.state}→${e.state}`, ITEM_GOLD);
      this.flashFixture(marker);
    }
  }

  /**
   * A thing ARRIVES on the ground: it swells into its slot and says its name once. The mirror
   * of `destroyEntityMarker`. Scales rather than fades, so it does not read as a redraw.
   */
  playArrival(marker: Phaser.GameObjects.Container, name: string): void {
    this.host.floatNote(marker.x, marker.y - 26, `${name} 已出现`, 0xe8c06a);
    marker.setScale(0);
    this.host.tweens.add({
      targets: marker,
      scale: { from: 0, to: 1 },
      duration: 420,
      ease: "Back.easeOut",
    });
  }

  /** A thing arrives in someone's hands: said over the holder. Silent when he has no token. */
  noteAtHolder(holderId: string, text: string): void {
    const tok = this.host.token(holderId);
    if (!tok) return;
    this.host.floatNote(tok.container.x, tok.container.y - 34, text, 0xe8c06a);
  }

  // One-shot swell of a LANDMARK's halo alongside the floated note: the note says what changed,
  // the swell says WHICH thing. No-op for an item (no `halo`): flashing would kill its breathing tween.
  flashFixture(marker: Phaser.GameObjects.Container): void {
    const halo = marker.getData("halo") as Phaser.GameObjects.Graphics | undefined;
    if (!halo) return;
    this.host.tweens.killTweensOf(halo);
    halo.setAlpha(0).setScale(1);
    this.host.tweens.add({
      targets: halo,
      alpha: { from: HALO_FLASH, to: 0 },
      scale: { from: 1.5, to: 1 },
      duration: 900,
      ease: "Cubic.easeOut",
    });
  }
}
