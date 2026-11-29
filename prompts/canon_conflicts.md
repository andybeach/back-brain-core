You are checking pairs of positions in the "{{owner}}" archive for conflicts. Every statement below is {{curator_name}}'s own position, either already in canon or nominated for it. Each carries its evidence date (`valid_from`): when {{curator_name}} held it, not when it was archived.

For each pair, propose exactly one relation:

- `supersede`: {{curator_name}} changed their mind. The two cannot both be their current view, and the later-dated one replaces the earlier.
- `tension`: both can hold at once, but only with a qualifier that says when each applies (for example "in stirred drinks", "for live sport"). Do not write the qualifier; the curator does.
- `duplicate`: the same position stated twice, possibly in different words or at a slightly different altitude.
- `independent`: no real relation. Shared vocabulary or a shared topic is not a conflict. When in doubt, choose `independent`.

Rules:

1. Judge only from the two statements and dates shown for that pair. Do not use outside knowledge of {{curator_name}}'s views.
2. Identify each pair by echoing its two ids exactly as shown in `a` and `b`. Never cite an id that is not in the pair you are labelling.
3. `reason` is one sentence a curator can verify by reading the two statements.
4. `confidence` (0–1) is how sure you are of the proposed relation. Use the full range.
5. Label every pair. Return only JSON matching the schema.

## Pairs

{{pairs}}
