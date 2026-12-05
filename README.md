# ADV-Lib and Tag add-on for PowerWhittle

Looks at the pictures of the files in PowerWhittle's Library and suggests tags for what they
show (eagle, snowman, Celtic knot, lettering), and lets the Library's search find files by
meaning: search "snowman" and snowmen nobody tagged show up, marked "looks like".

It runs on your own computer and works offline. Nothing is sent anywhere.

## Install

In PowerWhittle: **Gadgets > Add-ons > ADV-Lib and Tag**. The Library then gains **Auto Tag**
(new files are tagged as they come in), **Retag** on the right-click menu, and search by
meaning. The download is about 800 MB, most of it the picture model.

Everything else in the Library (favourites, duplicates, missing and damaged files, name and
folder suggestions, search by words) is built into PowerWhittle and works without this add-on.

## What it suggests

`words.txt` lists the subjects it may suggest, `templates.txt` how each is put to the model,
and `settings.txt` how sure it must be. All three are plain text beside the program and can
be edited; a changed list is read the next time PowerWhittle starts the program.

Tags name what a piece shows, never what it is made of: no "relief", "carving" or "wood".

## What the program does

PowerWhittle runs it; you never need to.

```text
powerwhittle-adv-lib-tag serve            requests on standard input, one JSON answer a line
powerwhittle-adv-lib-tag tag PICTURE...   each picture's suggested tags, for checking by hand
powerwhittle-adv-lib-tag convert IN OUT   a 16-bit copy of the model (used by releases)
```

In `serve`, PowerWhittle sends `picture <path>` (answered with the picture's vector and
suggested tags) or `text <words>` (answered with the words' vector), and `quit`.

## Licence

The program: see [LICENSE](LICENSE). The picture model: Google's SigLIP 2 base, Apache 2.0;
see [NOTICE](NOTICE).
