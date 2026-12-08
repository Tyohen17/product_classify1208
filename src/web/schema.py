from pydantic import BaseModel


class Item(BaseModel):
    name: str

class Result(BaseModel):
    category: str