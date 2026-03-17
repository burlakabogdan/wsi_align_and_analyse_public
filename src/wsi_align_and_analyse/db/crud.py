"""CRUD operations for the database."""
from typing import Union, Optional

from sqlalchemy.orm import Session

from . import models

def get_wsi_files_by_project(db: Session, project_id: int) -> list[models.WsiFile]:
    """Get all WSI files for a given project."""
    return db.query(models.WsiFile).filter(models.WsiFile.project_id == project_id).all()

def update_wsi_position(db: Session, wsi_id: int, pos_x: float, pos_y: float) -> Optional[models.WsiFile]:
    """Update the position of a WSI file."""
    wsi_file = db.query(models.WsiFile).filter(models.WsiFile.id == wsi_id).first()
    if wsi_file:
        wsi_file.pos_x = pos_x
        wsi_file.pos_y = pos_y
        db.commit()
        db.refresh(wsi_file)
    return wsi_file

def update_wsi_lock_status(db: Session, wsi_id: int, is_locked: bool) -> Optional[models.WsiFile]:
    """Update the lock status of a WSI file."""
    wsi_file = db.query(models.WsiFile).filter(models.WsiFile.id == wsi_id).first()
    if wsi_file:
        wsi_file.is_locked = is_locked
        db.commit()
        db.refresh(wsi_file)
    return wsi_file

def update_wsi_transform(
    db: Session,
    wsi_id: int,
    *,
    pos_x: Optional[float] = None,
    pos_y: Optional[float] = None,
    turn_degree: Optional[float] = None,
    m00: Optional[float] = None,
    m01: Optional[float] = None,
    m02: Optional[float] = None,
    m10: Optional[float] = None,
    m11: Optional[float] = None,
    m12: Optional[float] = None,
) -> Optional[models.WsiFile]:
    """Update affine transform and/or position/rotation of a WSI file.

    Any parameter left as *None* will be kept unchanged.
    """
    wsi_file = db.query(models.WsiFile).filter(models.WsiFile.id == wsi_id).first()
    if not wsi_file:
        return None

    if pos_x is not None:
        wsi_file.pos_x = pos_x
    if pos_y is not None:
        wsi_file.pos_y = pos_y
    if turn_degree is not None:
        wsi_file.turn_degree = turn_degree

    if m00 is not None:
        wsi_file.m00 = m00
    if m01 is not None:
        wsi_file.m01 = m01
    if m02 is not None:
        wsi_file.m02 = m02
    if m10 is not None:
        wsi_file.m10 = m10
    if m11 is not None:
        wsi_file.m11 = m11
    if m12 is not None:
        wsi_file.m12 = m12

    db.commit()
    db.refresh(wsi_file)
    return wsi_file

def update_wsi_gamma(db: Session, wsi_id: int, gamma: float) -> Optional[models.WsiFile]:
    """Update the gamma value of a WSI file."""
    wsi_file = db.query(models.WsiFile).filter(models.WsiFile.id == wsi_id).first()
    if wsi_file:
        wsi_file.gamma = gamma
        db.commit()
        db.refresh(wsi_file)
    return wsi_file
