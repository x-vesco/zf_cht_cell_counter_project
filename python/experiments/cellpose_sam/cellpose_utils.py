import numpy as np
from cellpose import metrics

## formula to calculate overall accuracy for each epoch
def calculate_overall_accuracy(exp, cal):
    if len(exp) != len(cal):
        raise ValueError("Lengths of experimental and calculated data do not match.")
    return sum(100 * (1 - abs((c - e) / e)) for e, c in zip(exp, cal)) / len(exp)

## to get metrics
def flatten_average_precision(masks_true, masks_pred, thresholds):
    """
    wrapper function to find mean average precision (ap), true positives (tp), false positives (fn), and false negatives (fn)
    args:
        masks_true: list of np.darray(s) : ground true masks
        masks_pred: list of np.darray(s) : predicted masks
        thresholds (list): list of IOU thresholds for each evaluation
    returns:
        prec_results_dict (dict): a dictionary where each metrics, threshold pair is a name and values are metrics -- recall and f1 score are also calculated
    note: cellpose, metrics needs to be loaded
    """
    ap, tp, fp, fn = metrics.average_precision(masks_true, masks_pred, thresholds)
    tp_mean = tp.mean(axis=0)
    fp_mean = fp.mean(axis=0)
    fn_mean = fn.mean(axis=0)
    prec_results_dict = {}
    for i, th in enumerate(thresholds):
        ap_sum = tp_mean[i] / (tp_mean[i] + fp_mean[i]) if (tp_mean[i] + fp_mean[i]) > 0 else 0
        recall = tp_mean[i] / (tp_mean[i] + fn_mean[i]) if (tp_mean[i] + fn_mean[i]) > 0 else 0
        f1_score = (2 * ap_sum * recall) / (ap_sum + recall) if (ap_sum+ recall) > 0 else 0
        prec_results_dict[f"tp_{th}"] = tp_mean[i]
        prec_results_dict[f"fp_{th}"] = fp_mean[i]
        prec_results_dict[f"fn_{th}"] = fn_mean[i]
        prec_results_dict[f"ap_{th}"] = ap_sum
        prec_results_dict[f"recall_{th}"] = recall
        prec_results_dict[f"f1_score_{th}"] = f1_score

    return(prec_results_dict)
