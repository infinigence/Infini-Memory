"""MemVenus: a plug-in read path that decides late for cross-session questions.

Write path (per session):  extract -> find candidates -> align -> append ops.
Read path (per question):  parse -> scope by person -> select (batched) -> group -> aggregate in code -> view.
"""

__version__ = "0.1.0"
