"""
Package Modular ABSA IndoBERT & IndoBERTweet
Tugas Akhir: Analisis Sentimen Berbasis Aspek Ulasan Pariwisata Bahari Lampung
Penulis: Aisyah Musfirah
"""

from importlib import import_module

_EXPORTS = {
    "setup_environment": (".utils", "setup_environment"),
    "load_raw_data": (".preprocessing", "load_raw_data"),
    "preprocess_indobertweet": (".preprocessing", "preprocess_indobertweet"),
    "clean_reviews": (".preprocessing", "clean_reviews"),
    "label_with_gemini": (".labeling", "label_with_gemini"),
    "create_audit_sample": (".labeling", "create_audit_sample"),
    "calculate_kappa_score": (".labeling", "calculate_kappa_score"),
    "split_reviews": (".dataset_prep", "split_reviews"),
    "format_sentence_pairs": (".dataset_prep", "format_sentence_pairs"),
    "prepare_tokenizer": (".model_trainer", "prepare_tokenizer"),
    "compute_metrics": (".model_trainer", "compute_metrics"),
    "train_model": (".model_trainer", "train_model"),
    "run_testing": (".evaluation", "run_testing"),
    "plot_confusion_matrix": (".evaluation", "plot_confusion_matrix"),
    "export_error_analysis": (".evaluation", "export_error_analysis"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute_name = _EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
