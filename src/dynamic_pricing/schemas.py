from __future__ import annotations

from pydantic import BaseModel, Field


class ProductPricingRequest(BaseModel):
    category: str
    customer_segment: str
    base_cost: float = Field(gt=0)
    current_price: float = Field(gt=0)
    competitor_price: float = Field(gt=0)
    inventory_level: int = Field(ge=0)
    demand_index: float = Field(gt=0)
    seasonality_index: float = Field(gt=0)
    page_views: int = Field(ge=0)
    conversion_rate: float = Field(ge=0, le=1)
    flash_sale: int = Field(ge=0, le=1)


class BatchPricingRequest(BaseModel):
    products: list[ProductPricingRequest]
