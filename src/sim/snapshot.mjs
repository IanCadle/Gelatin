// What every saved state has in common.

export const SIM_SCHEMA = 'gelatin.sim.v1';

// Every saved state says what made it, so one kind can never be loaded as another.
export const stamp = (kind, data) => ({ schema: SIM_SCHEMA, kind, ...data });

export const checkSnapshot = (snapshot, kind) => {
  if (snapshot?.schema !== SIM_SCHEMA || snapshot.kind !== kind)
    throw new Error(
      `Expected a "${kind}" snapshot, got ${snapshot?.schema === SIM_SCHEMA ? `"${snapshot.kind}"` : 'something that is not a gelatin snapshot'}.`,
    );
};
