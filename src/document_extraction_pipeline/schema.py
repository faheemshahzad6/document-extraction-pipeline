"""The fixed schema the model must fill, as a Pydantic model."""

from pydantic import BaseModel, ConfigDict, Field


class Item(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str | None = None
    count: str | None = None
    price: str | None = None


class Receipt(BaseModel):
    model_config = ConfigDict(extra="ignore")
    subtotal: str | None = None
    tax: str | None = None
    service: str | None = None
    discount: str | None = None
    total: str | None = None
    cash: str | None = None
    change: str | None = None
    card: str | None = None
    items: list[Item] = Field(default_factory=list)
