import type { Bank } from "./bankTypes";
import { B0 } from "./bank0";
import { B1 } from "./bank1";
import { B2 } from "./bank2";
import { B3 } from "./bank3";
import { B4 } from "./bank4";
import { B5 } from "./bank5";
import { B6 } from "./bank6";
import { B7 } from "./bank7";

const base: Bank = { ...B0, ...B1, ...B2, ...B3, ...B4, ...B5, ...B6 };

/** Merge the extra find-the-bug items into each lesson's practice list. */
export const BANK: Bank = Object.fromEntries(Object.keys({ ...base, ...B7 }).map((id) => [id, [...(base[id] ?? []), ...(B7[id] ?? [])]]));
