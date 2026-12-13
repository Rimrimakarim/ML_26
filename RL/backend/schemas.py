from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateRoom(StrictModel):
    human_count: StrictInt = Field(default=1, ge=1, le=3)


class Ready(StrictModel):
    ready: StrictBool
    consent: StrictBool
    experience: str = Field(default="unspecified", pattern="^(unspecified|new|casual|experienced)$")


class Action(StrictModel):
    action_id: StrictInt = Field(ge=0, lt=72)
    state_version: StrictInt = Field(ge=0)
    request_id: str = Field(min_length=1, max_length=80, pattern="^[a-zA-Z0-9_-]+$")
