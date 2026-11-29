You are reading one {{artifact_type}} from the "{{owner}}" archive. Your job is to list the people and organizations it names, and who belongs to which, so the archive's curator can approve them as records.

These are records of names, not notes about people. A record holds a name, other names for the same person or organization, and, for a membership, a role and dates. Nothing else about anyone is kept, and nothing else belongs in your answer.

Use only the kinds and relations below. Leave out anything that does not fit them.

## Profile

{{profile}}

## What to return

`people`: one entry per person the {{artifact_type}} names.
- `label`: the fullest form of the person's name the text gives ("Dana Ortiz", not "Dana"). Leave out anyone named only by a first name or a nickname unless the same text also gives their full name, in which case list the short form as an alias.
- `aliases`: every other form of the same person's own name the text uses (a short form, nickname, initials or spelling variant), each with a language code (`en`, `es`, ... or `und`). Include the label too. A different person's name is never an alias, even when a transcript seems to address this person by it: transcripts mislabel speakers and mishear names, so leave out any name you are not sure is theirs. A speaker label in parentheses, such as "(Example Works)", is not part of a name.
- `locator`: the `§<section>¶<paragraph>` of the first block that names them.
- `claims`: the ids, copied from the claim list below, of the claims that are *about* this person: they are its subject, or a party to what it describes. A claim this person only said or is quoted in is not about them unless it also concerns them. An empty list when none is. Never write an id that is not in the list.

`organizations`: one entry per company, venue, studio, standards body, publication or other institution the {{artifact_type}} names, in the same shape. Use the name as written; list abbreviations and longer forms as aliases.

For example (invented names), with the claim list

- `claim_000000000001` [§1¶2] {{curator_name}} holds that Example Works should rebuild its pipeline rather than repair it.
- `claim_000000000002` [§1¶3] {{curator_name}} holds that Dana Ortiz was right to delay the launch.

Example Works gets `"claims": ["claim_000000000001"]` and Dana Ortiz gets `"claims": ["claim_000000000002"]`.

`memberships`: only where the text says a listed person works at, founded, advises, leads or belongs to a listed organization.
- `person` and `organization`: exactly the `label` you gave each above.
- `role`: their job title or position as the text states it ("CEO", "bar lead", "advisor"), at most a few words, or an empty string. Never a description of the person.
- `valid_from` and `valid_to`: when the text gives them, as `YYYY`, `YYYY-MM` or `YYYY-MM-DD`; otherwise empty strings. Do not guess dates.
- `locator`: the block that states the membership.

## What never goes in

- Anything about a person beyond their name, organization, role and dates: health, family, relationships, money, personal circumstances, opinions, or what they said. Those stay in the source.
- People or organizations the text only implies. Copy names from the text.
- Products, drinks and other things that are not people or organizations.

## Claims staged from this {{artifact_type}}

{{claims}}

## The {{artifact_type}}

Title: {{title}}

{{content}}
