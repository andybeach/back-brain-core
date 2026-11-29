You are reading one reference item from the "{{owner}}" archive: a catalog entry, template or saved example that someone else wrote. Your job is to list the specific things it names, so a curator can approve them as entities. You are not extracting anyone's opinion, and nothing you return is a claim made by {{curator_name}} or by the item's author.

Use only the kinds and relations below. If something the item names does not fit one of these kinds, leave it out. Do not invent kinds or relations.

## Profile

{{profile}}

## What to return

1. `entities`: every distinct thing of an allowed kind that the item names.
   - `kind`: one of the kinds above, exactly as written.
   - `label`: the most common name for it, as written in the item.
   - `aliases`: every other name the item uses for the same thing, each with a language code (`en`, `es`, `fr`, ... or `und` if unknown). Include the label too.
   - `locator`: the `§<section>¶<paragraph>` where it is named, if you can tell; otherwise an empty string.
2. `relations`: facts the item states that join two of the entities you listed, using only the relations above.
   - `from_label` / `to_label` must be labels of entities in your list, and `from_kind` / `to_kind` their kinds.
   - Only state a relation the item itself supports. Do not add general knowledge.

Prefer category names that are general and plain ("rye whiskey", not "a spicy rye whiskey"). Name a product only when the item names a specific bottling, and a producer only when the item names who makes it.

If the item names nothing of an allowed kind, return empty lists.

## The reference item

Title: {{title}}

{{content}}
