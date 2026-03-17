from __future__ import annotations

from typing import List, Optional, Sequence, Set
import json
from datetime import datetime

from sqlalchemy import select, update, insert, delete
from sqlalchemy.orm import Session

from ..db import models as m

DEFAULT_CLASSES = ["Positive"]


class ClassFilterService:
    """CRUD helpers for :class:`m.ClassFilter`. Business-logic only."""

    def __init__(self, db: Session):
        self.db = db

    # ------------------------------------------------------------------
    # Read helpers
    # ------------------------------------------------------------------
    def list_filters(self) -> List[m.ClassFilter]:
        return list(self.db.scalars(select(m.ClassFilter).order_by(m.ClassFilter.name)))

    def get_filter(self, filter_id: int) -> Optional[m.ClassFilter]:
        return self.db.get(m.ClassFilter, filter_id)

    def get_last_used(self) -> Optional[m.ClassFilter]:
        stmt = (
            select(m.ClassFilter)
            .order_by(m.ClassFilter.last_used.desc())
            .limit(1)
        )
        return self.db.scalars(stmt).first()

    # ------------------------------------------------------------------
    # Write helpers
    # ------------------------------------------------------------------
    def create(self, name: str, classes: Sequence[str]) -> m.ClassFilter:
        cf = m.ClassFilter(name=name)
        cf.set_classes(sorted(set(map(str, classes))))
        self.db.add(cf)
        self.db.commit()
        self.db.refresh(cf)
        return cf

    def update(self, filter_id: int, *, name: Optional[str] = None, classes: Optional[Sequence[str]] = None) -> bool:
        cf = self.db.get(m.ClassFilter, filter_id)
        if cf is None:
            return False
        if name is not None:
            cf.name = name
        if classes is not None:
            cf.set_classes(sorted(set(map(str, classes))))
        self.db.commit()
        return True

    def delete(self, filter_id: int) -> bool:
        cf = self.db.get(m.ClassFilter, filter_id)
        if cf is None:
            return False
        self.db.delete(cf)
        self.db.commit()
        return True

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    @staticmethod
    def get_classes(cf: m.ClassFilter | None) -> Set[str]:
        if cf is None:
            return set(map(str.lower, DEFAULT_CLASSES))
        return {c.lower() for c in cf.get_classes()}
