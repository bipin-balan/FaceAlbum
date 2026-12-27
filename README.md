# FaceAlbum

Groups your photos by the people in them, then makes albums, collages and age-transition
videos to your requirements.
Everything runs on this computer, and your original photos are never moved or changed.

## Start

Double-click `facealbum.cmd`. The first run needs internet once if the packages or the two
face models are missing. The app then opens in your browser.

1. **Add photos**: enter a folder and press Scan. Scan again later to pick up new photos.
2. **People**: type a name under each face. Giving two groups the same name joins them.
3. **Unsorted faces**: faces seen only once, or not clearly matched. Assign or ignore them.
4. **Create**: choose who must, may or must not be in the photos, plus dates and layout.
   Tick "Save these settings as a recipe" to reuse them.

Results go to the `output` folder.

## Command line

    facealbum scan "D:\Photos"
    facealbum people
    facealbum name 3 "Mom"
    facealbum collage "Mom and Dad" --all Mom Dad --exclude Sam --since 2023 --title "Us" --save
    facealbum collage kids --any Sam Ana --layout polaroid --size a4 --format pdf
    facealbum album "Just Sam 2024" --all Sam --only --since 2024 --until 2024
    facealbum organize --by-year
    facealbum run "Mom and Dad"

- Layouts: `mosaic` (least cropping), `grid`, `hero` (first photo large), `polaroid`.
- Sizes: square, landscape, portrait, a4, letter, story, wallpaper, or e.g. `3000x2000`.
- `facealbum collage --help` lists every option.

## Working with names

- **People**: name a group once and every photo in it is tagged. Later scans recognize them.
- **Photos**: click a photo to see who is in it. Click a face to name it, or type a name with
  no face selected to tag someone whose face wasn't found, such as from behind.
- **Search**: type names and dates, then "Use in Create" to make something from the results.
- **A person's page** (click their face): start a collage, age video, album or enlargement.

Searches can look like this:

    Mom and Sam                    both in the photo
    Mom or Dad                     either one
    only Sam in 2023               nobody else
    Mom and Sam without Dad since 2021

On the command line:

    facealbum search "Mom and Sam since 2021"
    facealbum tag Grandpa "D:\Photos\beach.jpg"
    facealbum untag Grandpa "D:\Photos\beach.jpg"

Names are kept in FaceAlbum's library, not written into the photo files. Someone tagged without
a face is found by searches, collages, albums and person folders, but not by age videos or
eye alignment, which need the face.

## Two people at similar ages

Pairs photos of two people taken at about the same age, whatever year each was taken.

1. **People**: enter both birth dates (2015, 2015-06 or 2015-06-20).
2. If photos show "date unknown", or a scan has the wrong date, open the person, select the
   faces and use **Set date**. Only the index changes, not the photo file.
3. **Create**: tick "Pair two people at similar ages" and pick the two people.

On the command line:

    facealbum born Mom 1985-03-12
    facealbum born Sam 2015-06-20
    facealbum set-date 1992-07 "D:\Scans\beach.jpg"
    facealbum collage "Mom and Sam" --match-age Mom Sam --age-gap 1 --align-eyes

Each photo is used once, closest ages first. `--limit 12` gives 6 pairs across the age range.

## Age-transition video

Shows someone growing up: the eyes stay in one place while each photo fades into the next,
youngest first, with the age shown underneath. Makes an MP4 that plays in browsers and on phones.

1. **People**: enter the birth date (without one, the video shows the year instead).
2. Fix any "date unknown" or wrongly dated scans with **Set date**, since dates set the order.
3. **Create**: click the person, set Type to "Age video", press Create.

On the command line:

    facealbum video "Sam growing up" --all Sam
    facealbum video "Sam slow" --all Sam --seconds 2 --fade 1.5 --limit 30 --size landscape
    facealbum video "Mom and Sam" --match-age Mom Sam --size landscape

- The last one shows two people side by side at matching ages.
- Up to 60 photos are used unless you set a limit. With more, they are spread evenly over
  time, choosing the largest, most front-facing face for each moment.
- `--only` (Nobody else in the photo) and `--exclude` help keep the photos clean.
- There is no sound. Add music in any video editor.

## Eyes at a fixed position

Rotates, scales and crops each photo so the eyes are level, the same size and in the same spot.
Tick "Line up the eyes in every photo", or:

    facealbum collage "Sam growing up" --all Sam --align-eyes
    facealbum collage "Sam frames" --all Sam --align-eyes --per-page 1 --gap 0 --size 1080x1080

The second makes one file per photo, ready for a time-lapse. `--eye-x` and `--eye-y` move the
spot (50 is the center) and `--eye-size` sets how close the crop is. It follows the largest
face among the people you chose. The spot is relative to each photo's frame in the collage.

## Upscaling small or old photos

Uses AI to make low-resolution photos larger and sharper. The first use downloads a 4.9 MB
model; after that it works offline.

- **In collages and videos**: tick "Sharpen small photos with AI upscaling". Only photos that
  must be enlarged to fit are affected.
- **As separate copies**: under Create, set Type to "Enlarged photos". Originals are untouched.

On the command line:

    facealbum video "Sam growing up" --all Sam --upscale
    facealbum upscale "Old family photos" --all Grandma --factor 4
    facealbum upscale scans --files "D:\Scans\beach.jpg" --factor 2

- It invents plausible detail, so tiny faces can change slightly. Lower the strength (default
  60) for a more natural look, and don't rely on it to identify anyone.
- It is slow without a graphics card: about 20 seconds for a 960x630 photo on an 8-thread PC,
  and minutes for large ones. Copies over 100 megapixels are skipped.

## If grouping is off

- Different people in one group: `facealbum regroup --threshold 0.5` (stricter).
- One person split across groups: give the groups the same name, or try `--threshold 0.4`.
- Faces you have named, moved or removed are remembered when regrouping.

## Good to know

- Reads JPG, PNG, HEIC, WebP, TIFF and BMP. Videos can be made, but not read.
- iPhone HEIC photos are copied into albums and person folders as they are. To share them, tick
  "Save HEIC and TIFF photos as JPG", or add `--jpg` to `album` or `organize`. The date and
  other details are kept. Person folders made earlier keep their HEIC copies as well.
- Profiles, very small faces, young children and close relatives are harder to tell apart.
- Dates come from the photo's own data, then its file name, then when the file
  was last edited. That last one is only a guess, so age matching ignores it.
- `library` holds face data, which is personal. Delete that folder to erase it, along with
  the names and recipes.
- `organize` adds photos but never deletes, so remove old copies yourself after corrections.

## Tests

    .venv\Scripts\python -m pip install pytest
    .venv\Scripts\python -m pytest

## Credits

Face models from [OpenCV Zoo](https://github.com/opencv/opencv_zoo): YuNet (MIT) and SFace
(Apache 2.0). Upscaling model from [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
(BSD-3). They are downloaded on first use and are not part of this repository.
