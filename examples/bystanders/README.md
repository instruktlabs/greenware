# Bystanders

Twelve dressed adults for the background of a game: eight standing and four seated, each at three levels of detail. Arms, legs and head grow out of the body as one surface, so there is no seam when a person moves. One material can draw, tint and move them all.

Use them for a crowd that nobody walks up to. For a character that talks, walks or changes clothes, start with the [surveyor](../surveyor/README.md).

## Build, place and look

The shade needs Greenware's `skin` extra. From the checkout root:

```sh
npm ci
greenware build --program examples/bystanders/people.gw.py
python examples/bystanders/pack.py out/people out/crowd/people.glb
python examples/bystanders/place.py out/crowd/crowd.json --people 1000 --faces tools/crowd/pictures/faces.json --garments tools/crowd/pictures/garments.json
python -m http.server 8790
```

Then open `http://localhost:8790/tools/crowd/`. The [page](../../tools/crowd/page.js) shows the crowd in three.js, lets you change how many people there are, and can measure it. Leave out `--faces` and `--garments` for plain faces and clothes. [Many copies of a few models](../../docs/instancing.md#a-crowd-in-a-few-draws) has the numbers and explains how the drawing works. A copy of this folder from `greenware examples --copy` builds and packs, but the page is only in the checkout.

To see one person in more detail, build with `--params '{"only":"cardigan"}'`.

## Change the people

- **Colours, hair and clothes:** each row of `LOOKS` in [wardrobe.py](wardrobe.py) is one person: build, garment, lower half, hair, pose and six colours.
- **Cut:** `torso_rows` has the widths of the body and each garment from hem to neck. `SLEEVES` says how much of the arm is covered.
- **Detail:** `DETAIL` in [body.py](body.py) sets how many vertices go round the body at each level. Keep the numbers divisible by four, so that the armholes line up.
- **Shade:** `shade` is how dark the hidden places get, from 0 to 1. It is baked from the person's own shape and the floor.

After a change, look at the armpits, the hips and the neck up close, with the arms down and raised.

## What the numbers mean

Every vertex carries five values, by name in the bundle and as four bytes called `_LABEL` in the packed file.

| Value | In `_LABEL` | Meaning |
| --- | --- | --- |
| `matter` | byte 0, lower four bits | 1 skin, 2 hair, 3 top, 4 inner shirt, 5 lower half, 6 shoes, 7 trim, 8 eyes, brows and mouth |
| `limb` | byte 0, upper four bits | 0 body, 1 head, 2 left arm, 3 right arm |
| `follow` | byte 1, divided by 127 | How far the vertex turns with its limb. For the head, 0 to 1. For an arm, 0 to 1 turns it about the shoulder, and 1 to 2 also bends it at the elbow |
| `front` | byte 2, divided by 255 | On skin and cloth, how much of a picture shows. On hair, how much skin shows through, so that the hairline is soft |
| `shade` | byte 3, divided by 255 | 1 is open, and less is darker |

The packed file holds one mesh for each person and level, called `shirt.0` to `shirt.2`, with 20 bytes a vertex. Positions are whole numbers, and the scale on each node turns them into metres. `extras.crowd` lists each person's name, meshes, height, pose and the joints that an arm or head turns about. Any glTF viewer shows the near level of everyone in a row.

## Add pictures of faces and clothes

Pictures are optional. Without them, the eyes, brows and mouth are small coloured shapes and the clothes are plain.

The checkout has two sheets to start with, in [tools/crowd/pictures](https://github.com/instruktlabs/greenware/tree/main/tools/crowd/pictures): thirteen faces and eight garments. A copy of this folder does not include them, so download them from there.

Your own can come from any image tool, or be pictures you have the rights to. With no image tool, leave them out, or hand the request to a person who has one.

1. Get one sheet of invented adult faces in an even grid: facing the camera, level, in flat light, hair away from the face, on one plain background. Get one sheet of eight grey garments in two rows of four, in the order jacket, hoodie, shirt, blazer, jumper, cardigan, dungarees, dress, on plain green.
2. `python pictures.py check faces.png --kind faces --grid 4 4` names the tiles to make again. Look at the faces yourself too, and replace any that resembles a real person.
3. `python pictures.py mark faces.png --kind faces --grid 4 4 --out marks` draws rulers. Read the eyes, nose, mouth and chin from them and write the numbers in `marks.json`.
4. `python pictures.py fit faces.png --kind faces --marks marks/marks.json --source source.json --out fitted` lines the faces up, takes out the studio's light and blends the edges into one skin tone. The record in `source.json` says what made the sheet and why you may use it.
5. Pass the two JSON files to `place.py` with `--faces` and `--garments`. It writes their places into `crowd.json`, so keep them where they are. Then look at the heads from close up and from the side.

[Generated pictures for a crowd](https://github.com/instruktlabs/greenware/blob/main/docs/generated-crowd-pictures.md) has prompts you can copy and what to look for.

A fitted picture lies flat on the front of a standing or seated person. Places are measured from the neck joint, in metres.

| Sheet | Tiles | Across | Down |
| --- | --- | --- | --- |
| Faces | 256 x 256 pixels, up to 64 tiles | 0.23 m, centred | 0.23 m. The eyes are 0.132 m above the joint and 42% down the tile |
| Clothes | 256 x 512 pixels, one for each of the eight garments | 0.344 m, centred | 0.70 m, from 0.03 m below the joint |
