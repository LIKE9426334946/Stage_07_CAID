from importlib import import_module

__all__ = ["BaseModel", "config", "boundary_loss", "BaseModel_01"]


def __getattr__(name):
    """按需导入，避免 python -m 运行某个模块时提前加载它。"""
    if name == "config":
        return import_module(".config", __name__)
    if name in __all__:
        return getattr(import_module(".model", __name__), name)
    raise AttributeError(name)
