"""Persistence: SQLite through SQLAlchemy.

Only metadata, configurations and results are stored in the database. The
uploaded CSV bytes are written once to a file (never modified) and referenced
by path. Every row carries a workspace id, so two browsers talking to the same
server never see each other's datasets or experiments.
"""
import json
import os
import uuid

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from .errors import NotFound
from .utils import utcnow_iso


class Base(DeclarativeBase):
    pass


class DatasetRow(Base):
    __tablename__ = "datasets"
    id = Column(String(36), primary_key=True)
    workspace = Column(String(64), index=True, nullable=False)
    name = Column(String(200), nullable=False)
    filename = Column(String(255), nullable=False)
    stored_path = Column(String(400), nullable=False)
    sha256 = Column(String(64), nullable=False)
    size_bytes = Column(Integer, nullable=False)
    n_rows = Column(Integer, nullable=False)
    n_cols = Column(Integer, nullable=False)
    encoding = Column(String(20), nullable=False)
    delimiter = Column(String(4), nullable=False)
    created_at = Column(String(32), nullable=False)
    schema_json = Column(Text, nullable=False)
    target = Column(String(200))
    task_type = Column(String(20))


class ExperimentRow(Base):
    __tablename__ = "experiments"
    id = Column(String(36), primary_key=True)
    workspace = Column(String(64), index=True, nullable=False)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True, index=True)
    dataset_name = Column(String(200), nullable=False)
    study_id = Column(String(64), index=True)
    label = Column(String(200))
    status = Column(String(20), nullable=False)
    created_at = Column(String(32), nullable=False)
    finished_at = Column(String(32))
    duration_ms = Column(Float)
    task_type = Column(String(20))
    target = Column(String(200))
    issue = Column(String(20), index=True)
    severity = Column(String(20))
    severity_value = Column(Float)
    remediation = Column(String(40), index=True)
    model = Column(String(40), index=True)
    seed = Column(Integer)
    repeats = Column(Integer)
    primary_metric = Column(String(20))
    baseline_score = Column(Float)
    corrupted_score = Column(Float)
    remediated_score = Column(Float)
    recovery_pct = Column(Float)
    recovery_status = Column(String(30))
    engine = Column(String(40))
    config_json = Column(Text, nullable=False)
    dataset_meta_json = Column(Text)
    result_json = Column(Text)
    error = Column(Text)


def _to_float(v):
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


class Store:
    def __init__(self, db_url: str, data_dir: str):
        self.data_dir = data_dir
        os.makedirs(os.path.join(data_dir, "datasets"), exist_ok=True)
        connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
        self.engine = create_engine(db_url, connect_args=connect_args, future=True)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(self.engine, expire_on_commit=False, future=True)

    # ------------------------------------------------------------ datasets
    def save_dataset_file(self, dataset_id: str, data: bytes) -> str:
        rel = os.path.join("datasets", f"{dataset_id}.csv")
        path = os.path.join(self.data_dir, rel)
        tmp = path + ".part"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o444)  # the original upload is read-only from now on
        except OSError:
            pass
        return rel

    def read_dataset_file(self, row: DatasetRow) -> bytes:
        with open(os.path.join(self.data_dir, row.stored_path), "rb") as fh:
            return fh.read()

    def add_dataset(self, workspace, name, filename, data, info, schema, sha256) -> DatasetRow:
        ds_id = str(uuid.uuid4())
        rel = self.save_dataset_file(ds_id, data)
        row = DatasetRow(id=ds_id, workspace=workspace, name=name[:200], filename=filename[:255], stored_path=rel,
                         sha256=sha256, size_bytes=len(data), n_rows=info["rows"], n_cols=info["columns"],
                         encoding=info["encoding"], delimiter=info["delimiter"], created_at=utcnow_iso(),
                         schema_json=json.dumps(schema))
        with self.Session.begin() as s:
            s.add(row)
        return row

    def get_dataset(self, workspace, ds_id) -> DatasetRow:
        with self.Session() as s:
            row = s.get(DatasetRow, ds_id)
            if row is None or row.workspace != workspace:
                raise NotFound("Dataset", ds_id)
            return row

    def list_datasets(self, workspace):
        with self.Session() as s:
            return list(s.scalars(select(DatasetRow).where(DatasetRow.workspace == workspace).order_by(DatasetRow.created_at.desc())))

    def update_dataset(self, workspace, ds_id, **fields) -> DatasetRow:
        with self.Session.begin() as s:
            row = s.get(DatasetRow, ds_id)
            if row is None or row.workspace != workspace:
                raise NotFound("Dataset", ds_id)
            for k, v in fields.items():
                setattr(row, k, v)
            return row

    def delete_dataset(self, workspace, ds_id):
        with self.Session.begin() as s:
            row = s.get(DatasetRow, ds_id)
            if row is None or row.workspace != workspace:
                raise NotFound("Dataset", ds_id)
            path = os.path.join(self.data_dir, row.stored_path)
            for e in s.scalars(select(ExperimentRow).where(ExperimentRow.dataset_id == ds_id)):
                e.dataset_id = None
            s.delete(row)
        try:
            os.chmod(path, 0o644)
            os.remove(path)
        except OSError:
            pass

    # ------------------------------------------------------------ experiments
    def create_experiment(self, workspace, dataset: DatasetRow, cfg: dict, engine: str) -> ExperimentRow:
        meta = {"id": dataset.id, "name": dataset.name, "rows": dataset.n_rows, "columns": dataset.n_cols, "sha256": dataset.sha256}
        row = ExperimentRow(
            id=str(uuid.uuid4()), workspace=workspace, dataset_id=dataset.id, dataset_name=dataset.name,
            study_id=cfg.get("study_id"), label=cfg.get("label"), status="running", created_at=utcnow_iso(),
            task_type=cfg["task_type"], target=cfg["target"], issue=cfg["issue"],
            severity=str(cfg["corruption"]["severity"]), severity_value=_to_float(cfg["corruption"].get("value")),
            remediation=cfg["remediation"]["method"], model=cfg["model"]["name"], seed=cfg["split"]["seed"],
            repeats=cfg["repeats"], primary_metric=cfg["primary_metric"], engine=engine,
            config_json=json.dumps(cfg), dataset_meta_json=json.dumps(meta))
        with self.Session.begin() as s:
            s.add(row)
        return row

    def finish_experiment(self, workspace, exp_id, result: dict):
        pm = result["primary_metric"]
        cmp = result["comparison"][pm]
        with self.Session.begin() as s:
            row = s.get(ExperimentRow, exp_id)
            if row is None or row.workspace != workspace:
                raise NotFound("Experiment", exp_id)
            row.status = "completed"
            row.finished_at = result.get("finished_at") or utcnow_iso()
            row.duration_ms = result.get("duration_ms")
            row.baseline_score = _to_float(cmp.get("baseline"))
            row.corrupted_score = _to_float(cmp.get("corrupted"))
            row.remediated_score = _to_float(cmp.get("remediated"))
            row.recovery_pct = _to_float(cmp.get("recovery", {}).get("value"))
            row.recovery_status = cmp.get("recovery", {}).get("status")
            row.result_json = json.dumps(result)
            return row

    def fail_experiment(self, workspace, exp_id, message: str):
        with self.Session.begin() as s:
            row = s.get(ExperimentRow, exp_id)
            if row is not None and row.workspace == workspace:
                row.status = "failed"
                row.finished_at = utcnow_iso()
                row.error = message[:2000]

    def get_experiment(self, workspace, exp_id) -> ExperimentRow:
        with self.Session() as s:
            row = s.get(ExperimentRow, exp_id)
            if row is None or row.workspace != workspace:
                raise NotFound("Experiment", exp_id)
            return row

    def list_experiments(self, workspace, search=None, issue=None, model=None, task_type=None, status=None,
                         dataset_id=None, study_id=None, limit=500):
        q = select(ExperimentRow).where(ExperimentRow.workspace == workspace)
        if issue:
            q = q.where(ExperimentRow.issue == issue)
        if model:
            q = q.where(ExperimentRow.model == model)
        if task_type:
            q = q.where(ExperimentRow.task_type == task_type)
        if status:
            q = q.where(ExperimentRow.status == status)
        if dataset_id:
            q = q.where(ExperimentRow.dataset_id == dataset_id)
        if study_id:
            q = q.where(ExperimentRow.study_id == study_id)
        if search:
            like = f"%{search.strip()}%"
            q = q.where(ExperimentRow.dataset_name.ilike(like) | ExperimentRow.label.ilike(like) |
                        ExperimentRow.remediation.ilike(like) | ExperimentRow.model.ilike(like) |
                        ExperimentRow.target.ilike(like) | ExperimentRow.id.ilike(like))
        q = q.order_by(ExperimentRow.created_at.desc()).limit(max(1, min(int(limit), 2000)))
        with self.Session() as s:
            return list(s.scalars(q))

    def delete_experiment(self, workspace, exp_id):
        with self.Session.begin() as s:
            row = s.get(ExperimentRow, exp_id)
            if row is None or row.workspace != workspace:
                raise NotFound("Experiment", exp_id)
            s.delete(row)

    def clear_experiments(self, workspace) -> int:
        with self.Session.begin() as s:
            rows = list(s.scalars(select(ExperimentRow).where(ExperimentRow.workspace == workspace)))
            for r in rows:
                s.delete(r)
            return len(rows)

    def count_experiments(self, workspace) -> int:
        with self.Session() as s:
            return int(s.scalar(select(func.count()).select_from(ExperimentRow).where(ExperimentRow.workspace == workspace)) or 0)
