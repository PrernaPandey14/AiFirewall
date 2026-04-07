from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    service_name: str = "service"
    postgres_db: str = Field(default="aifirewall", alias="POSTGRES_DB")
    postgres_user: str = Field(default="aifirewall", alias="POSTGRES_USER")
    postgres_password: str = Field(default="aifirewall", alias="POSTGRES_PASSWORD")
    postgres_host: str = Field(default="postgres", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    redis_url: str = Field(default="redis://redis:6379/0", alias="REDIS_URL")
    kafka_bootstrap_servers: str = Field(default="kafka:9092", alias="KAFKA_BOOTSTRAP_SERVERS")
    kafka_topic_control: str = Field(default="stream-control", alias="KAFKA_TOPIC_CONTROL")
    kafka_topic_frames_raw: str = Field(default="frames.raw", alias="KAFKA_TOPIC_FRAMES_RAW")
    kafka_topic_detections: str = Field(default="detections", alias="KAFKA_TOPIC_DETECTIONS")
    kafka_topic_disarmed: str = Field(default="frames.disarmed", alias="KAFKA_TOPIC_DISARMED")
    kafka_topic_sanitized: str = Field(default="frames.sanitized", alias="KAFKA_TOPIC_SANITIZED")
    kafka_topic_alerts: str = Field(default="alerts", alias="KAFKA_TOPIC_ALERTS")
    stream_target_fps: int = Field(default=15, alias="STREAM_TARGET_FPS")
    enable_deepfake: bool = Field(default=True, alias="ENABLE_DEEPFAKE")
    enable_asr_fallback: bool = Field(default=True, alias="ENABLE_ASR_FALLBACK")
    asr_model_size: str = Field(default="tiny", alias="ASR_MODEL_SIZE")
    asr_chunk_seconds: int = Field(default=6, alias="ASR_CHUNK_SECONDS")
    asr_max_ahead_seconds: int = Field(default=45, alias="ASR_MAX_AHEAD_SECONDS")

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings(service_name: str = "service") -> Settings:
    return Settings(service_name=service_name)
