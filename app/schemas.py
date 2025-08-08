from typing import Dict, Any, List
from pydantic import BaseModel, Field, RootModel

# Flexible dict of features
class EmployeeFeatures(RootModel[Dict[str, Any]]):
    pass

class PredictRequest(BaseModel):
    items: List[EmployeeFeatures] = Field(..., description="List of employee feature dicts")

class PredictResponseItem(BaseModel):
    label: int
    prob: float

class PredictResponse(BaseModel):
    model_name: str
    n_items: int
    results: List[PredictResponseItem]
