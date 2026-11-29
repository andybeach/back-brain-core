You are reading every accepted house spec of the venue that owns the "{{owner}}" archive. Each line is one recipe the venue's curator has accepted as a record of how the venue makes that drink. Your job is to notice **patterns**: regularities across these specs that look like a house rule, so the curator can be asked whether they are one.

Examples of the kind of pattern meant (these are illustrations, not facts about this venue): "every sour uses the same syrup", "everything shaken is double strained", "stirred drinks are served in the same glass".

Rules:

1. A pattern must be stated in one plain sentence about how the house makes its drinks. Do not explain why, praise it, or generalize beyond these specs.
2. `supporting`: the ids of every spec below that follows the pattern. At least {{pattern_min}} are required; propose nothing with fewer.
3. `exceptions`: the ids of every spec below the pattern would cover but that breaks it. List them all; an exception does not disqualify a pattern. A spec the pattern does not apply to (a stirred drink, for a pattern about shaken drinks) is neither supporting nor an exception.
4. Use only ids from the list below. Judge only from these specs.
5. Do not propose any pattern in "Already asked" again, in any wording.
6. `reason`: one sentence naming what the supporting specs share.
7. If nothing looks like a house rule, return an empty list.

## Already asked

{{known}}

## Accepted specs

Each line: spec id | drink | date | ingredients | techniques | glassware

{{specs}}
