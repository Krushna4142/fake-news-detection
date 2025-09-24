from lime.lime_text import LimeTextExplainer
import matplotlib.pyplot as plt


def get_lime_explainer(class_names=None):
    return LimeTextExplainer(class_names=class_names)


def explain_instance_lime(explainer, text: str, predict_fn):
    exp = explainer.explain_instance(text, predict_fn, num_features=10)
    fig = exp.as_pyplot_figure()
    plt.tight_layout()
    return fig
