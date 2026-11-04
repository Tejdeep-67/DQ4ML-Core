import datetime
import json
from typing import Dict, Any, List, Optional
from sqlalchemy import create_engine, Column, String, Float, Integer, DateTime, JSON, Text
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()

class ExperimentRecord(Base):
    __tablename__ = 'experiments'

    id = Column(String, primary_key=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    
    # Dataset
    dataset_name = Column(String, nullable=False)
    dataset_rows = Column(Integer)
    dataset_columns = Column(Integer)
    target_column = Column(String, nullable=False)
    
    # Corruption
    corruption_type = Column(String, nullable=False)
    corruption_severity = Column(Float)
    corruption_parameters = Column(JSON)
    
    # Remediation
    remediation_strategy = Column(String, nullable=False)
    remediation_parameters = Column(JSON)
    
    # ML
    model_name = Column(String, nullable=False)
    random_seed = Column(Integer)
    
    # Results (Stored as JSON for flexibility)
    evaluation_metrics = Column(JSON)
    statistical_analysis_results = Column(JSON)
    shap_results = Column(JSON)
    
    # Status
    experiment_status = Column(String, nullable=False)
    error_message = Column(Text)
    
class ResearchRunRecord(Base):
    __tablename__ = 'research_runs'
    
    id = Column(String, primary_key=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    dataset_name = Column(String, nullable=False)
    target_column = Column(String, nullable=False)
    corruption_type = Column(String, nullable=False)
    corruption_severity = Column(Float)
    remediation_strategy = Column(String, nullable=False)
    model_name = Column(String, nullable=False)
    random_seed = Column(Integer)
    
    baseline_experiment_id = Column(String)
    corrupted_experiment_id = Column(String)
    remediated_experiment_id = Column(String)
    
    statistical_analysis_results = Column(JSON)
    shap_results = Column(JSON)
    status = Column(String)

class DatabaseManager:
    """
    Manages SQLite database connections and CRUD operations for experiments.
    """
    def __init__(self, db_url: str = "sqlite:///experiments.db"):
        self.engine = create_engine(db_url, echo=False)
        self.Session = sessionmaker(bind=self.engine)
        self.initialize_database()

    def initialize_database(self):
        """Creates all tables if they don't exist."""
        Base.metadata.create_all(self.engine)

    def save_experiment(self, result_dict: Dict[str, Any]) -> str:
        """
        Converts the structured dictionary from ExperimentRunner into a database record and saves it.
        Returns the experiment ID.
        """
        session = self.Session()
        try:
            # Parse datetime string from result_dict if present
            ts = datetime.datetime.utcnow()
            if 'timestamp' in result_dict:
                try:
                    ts = datetime.datetime.fromisoformat(result_dict['timestamp'])
                except ValueError:
                    pass
                    
            dataset_info = result_dict.get('dataset_info', {})
            original_shape = dataset_info.get('original_shape', (None, None))
            rows = original_shape[0] if isinstance(original_shape, tuple) and len(original_shape) > 0 else None
            cols = original_shape[1] if isinstance(original_shape, tuple) and len(original_shape) > 1 else None

            record = ExperimentRecord(
                id=result_dict['experiment_id'],
                timestamp=ts,
                dataset_name=dataset_info.get('name', 'unknown'),
                dataset_rows=rows,
                dataset_columns=cols,
                target_column=result_dict.get('target_column', 'unknown'),
                
                corruption_type=result_dict.get('corruption_type', 'None'),
                corruption_severity=result_dict.get('corruption_severity', 0.0),
                corruption_parameters=result_dict.get('corruption_metadata', {}),
                
                remediation_strategy=result_dict.get('remediation_strategy', 'None'),
                remediation_parameters=result_dict.get('remediation_metadata', {}),
                
                model_name=result_dict.get('model_name', 'unknown'),
                random_seed=result_dict.get('random_seed', 42),
                
                evaluation_metrics=result_dict.get('ml_evaluation', {}).get('metrics', {}),
                statistical_analysis_results=result_dict.get('statistical_analysis_results', {}),
                shap_results=result_dict.get('shap_results', {}),
                
                experiment_status=result_dict.get('experiment_status', 'FAILED'),
                error_message=result_dict.get('error_message')
            )
            
            session.add(record)
            session.commit()
            return record.id
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves an experiment by ID and returns it as a dictionary.
        """
        session = self.Session()
        try:
            record = session.query(ExperimentRecord).filter_by(id=experiment_id).first()
            if not record:
                return None
                
            return {
                "experiment_id": record.id,
                "timestamp": record.timestamp.isoformat() if record.timestamp else None,
                "dataset_name": record.dataset_name,
                "target_column": record.target_column,
                "dataset_shape": (record.dataset_rows, record.dataset_columns),
                "corruption_type": record.corruption_type,
                "corruption_severity": record.corruption_severity,
                "corruption_parameters": record.corruption_parameters,
                "remediation_strategy": record.remediation_strategy,
                "remediation_parameters": record.remediation_parameters,
                "model_name": record.model_name,
                "random_seed": record.random_seed,
                "evaluation_metrics": record.evaluation_metrics,
                "statistical_analysis_results": record.statistical_analysis_results,
                "shap_results": record.shap_results,
                "experiment_status": record.experiment_status,
                "error_message": record.error_message
            }
        finally:
            session.close()

    def get_all_experiments(self) -> List[Dict[str, Any]]:
        """
        Retrieves all experiments.
        """
        session = self.Session()
        try:
            records = session.query(ExperimentRecord).all()
            results = []
            for record in records:
                results.append({
                    "experiment_id": record.id,
                    "dataset_name": record.dataset_name,
                    "corruption_type": record.corruption_type,
                    "remediation_strategy": record.remediation_strategy,
                    "model_name": record.model_name,
                    "experiment_status": record.experiment_status
                })
            return results
        finally:
            session.close()

    def save_research_run(self, result_dict: Dict[str, Any]) -> str:
        """
        Saves a grouped research run and its associated sub-experiments.
        """
        session = self.Session()
        try:
            # Save inner experiments first
            b_id = None
            c_id = None
            r_id = None
            
            if result_dict.get('baseline'):
                b_id = self.save_experiment(result_dict['baseline'])
            if result_dict.get('corrupted'):
                c_id = self.save_experiment(result_dict['corrupted'])
            if result_dict.get('remediated'):
                r_id = self.save_experiment(result_dict['remediated'])
                
            ts = datetime.datetime.utcnow()
            if 'timestamp' in result_dict:
                try:
                    ts = datetime.datetime.fromisoformat(result_dict['timestamp'])
                except ValueError:
                    pass

            dataset_info = result_dict.get('dataset_info') or {}
            
            run_record = ResearchRunRecord(
                id=result_dict['research_run_id'],
                timestamp=ts,
                dataset_name=dataset_info.get('name', 'unknown'),
                target_column=result_dict.get('target_column', 'unknown'),
                corruption_type=result_dict.get('corruption_type', 'None'),
                corruption_severity=result_dict.get('corruption_severity', 0.0),
                remediation_strategy=result_dict.get('remediation_strategy', 'None'),
                model_name=result_dict.get('model_name', 'unknown'),
                random_seed=result_dict.get('random_seed', 42),
                
                baseline_experiment_id=b_id,
                corrupted_experiment_id=c_id,
                remediated_experiment_id=r_id,
                
                statistical_analysis_results=result_dict.get('statistical_analysis_results', {}),
                shap_results=result_dict.get('shap_results', {}),
                status=result_dict.get('experiment_status', 'FAILED')
            )
            
            session.add(run_record)
            session.commit()
            return run_record.id
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()
            
    def get_research_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        session = self.Session()
        try:
            record = session.query(ResearchRunRecord).filter_by(id=run_id).first()
            if not record:
                return None
                
            baseline = self.get_experiment(record.baseline_experiment_id) if record.baseline_experiment_id else None
            corrupted = self.get_experiment(record.corrupted_experiment_id) if record.corrupted_experiment_id else None
            remediated = self.get_experiment(record.remediated_experiment_id) if record.remediated_experiment_id else None
            
            return {
                "research_run_id": record.id,
                "timestamp": record.timestamp.isoformat() if record.timestamp else None,
                "dataset_name": record.dataset_name,
                "target_column": record.target_column,
                "corruption_type": record.corruption_type,
                "corruption_severity": record.corruption_severity,
                "remediation_strategy": record.remediation_strategy,
                "model_name": record.model_name,
                "random_seed": record.random_seed,
                "baseline": baseline,
                "corrupted": corrupted,
                "remediated": remediated,
                "statistical_analysis_results": record.statistical_analysis_results,
                "shap_results": record.shap_results,
                "experiment_status": record.status
            }
        finally:
            session.close()

    def get_all_research_runs(self) -> List[Dict[str, Any]]:
        session = self.Session()
        try:
            records = session.query(ResearchRunRecord).order_by(ResearchRunRecord.timestamp.desc()).all()
            results = []
            for record in records:
                results.append({
                    "research_run_id": record.id,
                    "timestamp": record.timestamp.isoformat() if record.timestamp else None,
                    "dataset_name": record.dataset_name,
                    "corruption_type": record.corruption_type,
                    "remediation_strategy": record.remediation_strategy,
                    "model_name": record.model_name,
                    "status": record.status
                })
            return results
        finally:
            session.close()

