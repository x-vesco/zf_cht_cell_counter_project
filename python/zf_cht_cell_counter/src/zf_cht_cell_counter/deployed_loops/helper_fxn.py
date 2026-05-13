import torch.nn.functional as F

def run_model_with_postproc_rescale(
    model,
    img,
    post_proc_rescale: int | None = None,
):
    """
    Run model on optionally resized square input, then resize prediction
    back to the original image size.
    Assumes img has shape: (B, C, H, W)
    """
    B, C, H_before, W_before = img.shape
    assert H_before == W_before, (
        f"H:{H_before} W:{W_before} tail rescaled images must be equal"
    )
    should_rescale = (
        post_proc_rescale is not None
        and int(post_proc_rescale) != int(H_before)
    )
    if should_rescale:
        assert isinstance(post_proc_rescale, int)
        img_in = F.interpolate(
            img,
            size=(post_proc_rescale, post_proc_rescale),
            mode="bilinear",
            align_corners=False,
        )
    else:
        img_in = img
    # run model on possibly smaller/larger input
    y_pred_small = model(img_in)
    if should_rescale:
        # bilinear because these are logits/probabilities
        y_pred = F.interpolate(
            y_pred_small,
            size=(H_before, W_before),
            mode="bilinear",
            align_corners=False,
        )
    else:
        y_pred = y_pred_small
    return y_pred
