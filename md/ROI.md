# **using .roi files**

## Guide to generating .roi files for comparision with your annotations

First, I made this junky video on how to do it:\
[![Watch the video](https://img.youtube.com/vi/Q6Hug5WSU5k/0.jpg)](https://youtu.be/Q6Hug5WSU5k)

The steps are also written out here:

1.  Navigate to an image in ImageJ (`Ctrl + O`) or **File → Open**\
2.  Add to Manager (`Ctrl + T`) or **Edit → Selection → Add to Manager**\
3.  Click the ROIs on the left-hand side (they look like `XXXX-XXXX` number combos), then on the right click **More \>\> Save...**\
4.  The file name should be `img_name.roi`.
    -   For example, if your image is `img_name_abc.tif`, rename it to `img_name_abc.roi`.\
    -   Depending on your OS, you may need to manually replace `.tif` with `.roi`.\
5.  Exit out of ROI Manager and hit **X** when asked to “Save as Overlay.”\
6.  Continue to the next image.
    -   If prompted, click **“Don’t Save”** changes.

## Using as benchmark for model "fit"

Once you have created enough ground truths to feel confident in trying out to see if this model works as tested, all you need to do is run `run_count` as you would before with the additional arg `--roi_dir` with the directory in which these `.roi` is saved.

Typically, this will be your `--img_dir`, too as these are the images you are running the model on!

The output will read as follows (these are example numbers):

```         
Annotator 1 - Avg # of Cells : 14.33
Annotator 2 - Avg # of Cells : 59.33
Average Precision: 0.98
Average Recall: 0.24
Average F1: 0.38
Average IOU: 0.38
```

Each of these metrics (Precision, Recall, IOU, F1) are on 0-1 scale with 1 reflecting complete agreement between the annotations according to that metric.

Here the `Annotator 1` will always be the `computer`. You are `Annotator 2`. As points of comparison, this is the inter-human agreement between Annika and Konur.

On Keyence Images:

```         
Annotator 1 - Avg # of Cells : 63.10
Annotator 2 - Avg # of Cells : 61.29
Average Precision: 0.70
Average Recall: 0.72
Average F1: 0.71
Average IOU: 0.71
```

On Chem Screen Images:

```         
Annotator 1 - Avg # of Cells : 31.25
Annotator 2 - Avg # of Cells : 33.40
Average Precision: 0.65
Average Recall: 0.61
Average F1: 0.63
Average IOU: 0.63
```

**Note** This is with allowing for 3 pixel distance in cell center for non-overlapping points.
