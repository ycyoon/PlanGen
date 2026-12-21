from qa.core import RUN, now, save

OUT = RUN / "xrag"


def progress(folder, phase, **kw):
    save(folder / "progress.json", dict(time=now(), phase=phase, **kw))
