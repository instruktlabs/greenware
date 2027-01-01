# Generated pictures for a crowd

Background people look far better with a picture of a face and of the cloth they wear. This page explains how to get two sheets of pictures, fit them to the [bystanders example](../examples/bystanders/README.md) and check them. The same steps work for your own models.

Greenware does not make pictures and does not call an image service. Use any image tool you have, including one built into your coding agent. If you have none, the crowd still works:

- **Use the two sheets in [tools/crowd/pictures](../tools/crowd/pictures/README.md).** They have thirteen faces and eight garments, made with the steps below.
- **Leave the pictures out.** The example draws plain faces and plain clothes by default.
- **Give the two prompts below to a person** who has an image tool, and ask for the files.
- **Use pictures you already have the rights to**, or draw the tiles yourself. They go through the same steps.

## 1. Ask for a sheet of faces

Ask for one picture with all the faces in it. Faces from one sheet share their light, size and style.

> One square picture holding sixteen separate head-and-neck photographs of invented adults, in an exact grid of 4 columns and 4 rows. Every tile is the same size and touches its neighbours. No gaps, lines, frames, text or numbers.
>
> Every head faces the camera squarely, upright, at the same size and in the same place in its tile. The pupils lie on one level line a little above the middle of the tile. The chin is well inside the tile, and there is clear space around the whole head. Mouth closed and relaxed. Eyes open, looking at the camera.
>
> The sixteen are ordinary, clearly different people aged 25 to 70, with many skin tones and face shapes mixed through every row. Rows 1 and 2 are men. Rows 3 and 4 are women. Hair is short or tied back, away from the face and ears. No glasses, hats, earrings or hands. Nobody looks like a famous person.
>
> Flat, even, white light from all sides. No shadows on the face, no shine and no colour cast. One plain mid-grey background behind everyone. Natural skin detail, like a plain identity photograph.

Ask for invented people only. Do not name a real person, and do not use somebody's photograph unless they agreed to this use.

## 2. Ask for a sheet of clothes

The cloth must be grey. The game multiplies it by each person's colour, so one picture serves every colour.

> One wide picture, 3:2, holding eight separate product photographs of clothing, in an exact grid of 4 columns and 2 rows. Every tile is the same size and touches its neighbours. No gaps, lines, frames, text, labels or logos.
>
> Each tile shows the front of one garment, worn by an invisible person: no skin, neck, head or hands. It is seen squarely from the front, upright and symmetrical, and fills most of its tile. The sleeves hang down at the sides, slightly away from the body.
>
> Row 1, left to right: a zipped rain jacket; a hooded sweatshirt with a front pocket; a buttoned shirt with a collar; a two-button blazer over a plain top. Row 2: a cable-knit jumper; a buttoned cardigan over a plain top; a denim bib with shoulder straps over a T-shirt; a plain dress with a belt.
>
> All cloth is neutral grey of about the same middle brightness, with no colour. Folds, seams, buttons and zips are clear. Flat, even, white light. One plain, evenly lit, pure green background behind every garment.

## 3. Check the sheets

```sh
python examples/bystanders/pictures.py check faces.png --kind faces --grid 4 4
python examples/bystanders/pictures.py check clothes.png --kind garments --grid 4 2
```

It names each tile that will not fit well, and the words to add to your next request. It finds heads that are cut off, uneven light, a busy background and cloth that has a colour. Look at the sheet yourself as well. The script cannot tell if an ear is missing or if two people look alike.

Look for a face that resembles a real person, such as an actor or a politician. It can happen even when the prompt asks for invented people. Make the sheet again if you find one.

If one tile is bad, ask for the whole sheet again. Replacing a single tile often gives a face with other light.

## 4. Say where things are

```sh
python examples/bystanders/pictures.py mark faces.png --kind faces --grid 4 4 --out marks/faces
```

This writes pages with rulers from 0 to 100 over each tile, and an empty `marks.json`. Read the places from the pages and fill them in:

- **Faces:** both pupils, the base of the nose, the middle of the mouth, and the chin, as `[across, down]`.
- **Clothes:** `neck`, `waist` and `hem` down the tile, and `left` and `right` for the sides of the body at the chest, without the sleeves.

An agent that can look at pictures can do this. If you use a face detector instead, check its points on the same pages.

## 5. Fit them

Write a `source.json` for each sheet with `made_with`, `prompt`, `date` and `rights`. For faces add `shows`, for example "invented adults". Then run:

```sh
python examples/bystanders/pictures.py fit faces.png --kind faces --marks marks/faces/marks.json --source faces-source.json --groups broad=0-7 slim=8-15 --out out/crowd
python examples/bystanders/pictures.py fit clothes.png --kind garments --marks marks/clothes/marks.json --source clothes-source.json --out out/crowd
python examples/bystanders/place.py out/crowd/crowd.json --faces out/crowd/faces.json --garments out/crowd/garments.json
```

`--groups` says which faces suit the broad and the slim builds. The step does four things that a plain copy does not:

- **It moves each mark to where the model has it.** All the eyes, mouths and hems then line up.
- **It gives the whole head one skin tone.** The neck, ears and hands use the same one, and the hair takes its colour from the picture too.
- **It takes out the studio's light.** Cheeks that darken towards the side would end in a visible rim on the head.
- **It carries the colours at the edge outwards** until they settle into the skin tone, so the picture has no edge.

The source record stays in the JSON file next to the picture. Keep the original sheet too.

## 6. Look at it

Open the [crowd page](instancing.md#a-crowd-in-a-few-draws) and check these from close up, from the side and from far away:

- **Edge of the face.** The cheeks, jaw and forehead should run into the head without a line or a change of tone. If you see one, check the marks for the chin and the eyes first. Then ask for flatter light.
- **Hairline and hair colour.** A stray curl on the forehead leaves a smudge. Ask for hair tied back.
- **Neck and hands.** They should match the face.
- **Eyes.** They should sit level, at the same height on everyone.
- **Neighbours.** Two equal faces side by side mean that there are too few faces. `place.py` keeps them 1.2 m apart.

Keep the sheets out of a public repository unless you have the right to publish them.
