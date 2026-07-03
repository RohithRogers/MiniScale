import io
import struct
from typing import Any

import torch
from torch import Tensor


class Message:
    TYPE_TENSOR = 1
    TYPE_TENSORS = 2
    TYPE_TEXT = 3
    TYPE_GRADIENT = 4
    TYPE_CHECKPOINT = 5
    TYPE_CONTROL = 6
    TYPE_OBJECT = 7

    def __init__(self, payload: Any, message_type: int | None = None):
        self.payload = payload
        self.message_type = message_type or self._infer_message_type(payload)

    @staticmethod
    def _infer_message_type(payload: Any) -> int:
        if isinstance(payload, Tensor):
            return Message.TYPE_TENSOR
        if isinstance(payload, list) and all(isinstance(item, Tensor) for item in payload):
            # Could be TENSORS or GRADIENT, we'll default to TENSORS
            return Message.TYPE_TENSORS
        if isinstance(payload, dict) and all(isinstance(item, Tensor) for item in payload.values()):
            # Commonly used for checkpoints
            return Message.TYPE_CHECKPOINT
        if isinstance(payload, (str, bytes, bytearray)):
            # If it's a simple string, it might be a control message, but we'll default to TEXT
            return Message.TYPE_TEXT
        return Message.TYPE_OBJECT

    def to_bytes(self) -> bytes:
        if isinstance(self.payload, (bytes, bytearray)):
            payload_bytes = bytes(self.payload)
        elif self.message_type == self.TYPE_TEXT and isinstance(self.payload, str):
            payload_bytes = self.payload.encode("utf-8")
        else:
            # Use torch.save for tensors, lists of tensors, dicts, and generic objects
            buffer = io.BytesIO()
            torch.save(self.payload, buffer)
            payload_bytes = buffer.getvalue()

        header = struct.pack("!B Q", self.message_type, len(payload_bytes))
        return header + payload_bytes

    @classmethod
    def from_bytes(cls, data: bytes) -> "Message":
        if len(data) < 9:
            raise ValueError("Message too short")

        message_type = struct.unpack("!B", data[0:1])[0]
        payload_length = struct.unpack("!Q", data[1:9])[0]
        payload_bytes = data[9:9 + payload_length]

        if len(payload_bytes) != payload_length:
            raise ValueError("Incomplete message payload")

        if message_type == cls.TYPE_TEXT:
            payload = payload_bytes.decode("utf-8")
        else:
            buffer = io.BytesIO(payload_bytes)
            # torch.load handles tensors, dicts, lists, and general objects saved via torch.save
            payload = torch.load(buffer, map_location="cpu", weights_only=False)

        return cls(payload, message_type=message_type)
