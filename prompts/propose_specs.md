You are reading one {{artifact_type}} from the "{{owner}}" archive. It belongs to the venue that owns this archive: it is the venue's own list of what it serves ({{artifact_type}} = `menu`) or the venue's own house recipes ({{artifact_type}} = `spec-sheet`). Your job is to list the drinks it names and, for a spec sheet, what each recipe uses, so the venue's curator can approve them as records.

These are records, not opinions. Do not state any rule, preference or position, and do not generalize across drinks.

Use only the kinds and relations below. Leave out anything that does not fit them.

## Profile

{{profile}}

## What to return

`drinks`: one entry per drink the {{artifact_type}} names, in order.
- `label`: the drink's name as written.
- `aliases`: every other name the {{artifact_type}} uses for the same drink, each with a language code (`en`, `es`, `fr`, ... or `und`). Include the label too.
- `locator`: the `§<section>¶<paragraph>` of the block that names the drink. On a spec sheet, use the first block of that drink's section.
- `riff_of`: the name of another drink this one is explicitly described as a variant or riff of, or an empty string. Only when the text says so.
- `ingredients`: spec sheets only (empty for a menu). One entry per ingredient line:
  - `label`: a plain, general name ("rye whiskey", "lemon juice", "rich honey syrup").
  - `kind`: `product` only when the line names a specific bottling; otherwise `ingredient`.
  - `locator`: the `§<section>¶<paragraph>` of that ingredient's line.
  - `amount`: the quantity exactly as written ("2", "3/4", "1 ½"), or an empty string.
  - `unit`: the unit as written ("oz", "ml", "dashes", "barspoon"), or an empty string.
- `techniques`: spec sheets only. Each preparation method the recipe states ("shake", "stir", "double strain", "build"), with its line's `locator`.
- `glassware`: spec sheets only. The serving vessel the recipe states, with its line's `locator`; at most one, or an empty list.

Copy names from the text. Do not add ingredients, methods or glassware the text does not state.

## The {{artifact_type}}

Title: {{title}}

{{content}}
