import socket
import struct
from typing import Any

from communication.message import Message


class SocketBackend:
    def __init__(self, host='localhost', port=12345):
        self.host = host
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((self.host, self.port))

    def listen(self, backlog=5):
        self.sock.listen(backlog)
        print(f"Listening on {self.host}:{self.port}")

    def connect(self, port):
        out_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        out_sock.connect((self.host, port))
        print(f"Connected to {self.host}:{port}")
        return out_sock

    def accept_connection(self):
        conn, addr = self.sock.accept()
        print(f"Connection accepted from {addr}")
        return conn

    def send_data(self, conn, data):
        message = Message(data)
        conn.sendall(message.to_bytes())

    def receive_data(self, conn, buffer_size=1024) -> Any:
        header = self._recv_exact(conn, 9, buffer_size)
        if not header:
            return None

        message_type = struct.unpack('!B', header[0:1])[0]
        message_length = struct.unpack('!Q', header[1:9])[0]
        payload = self._recv_exact(conn, message_length, buffer_size)
        if payload is None:
            raise ConnectionError('Socket closed before the full message was received')

        message_bytes = header + payload
        message = Message.from_bytes(message_bytes)
        return message.payload

    def _recv_exact(self, conn, expected_size, buffer_size=1024):
        chunks = bytearray()
        while len(chunks) < expected_size:
            chunk = conn.recv(min(buffer_size, expected_size - len(chunks)))
            if not chunk:
                return None
            chunks.extend(chunk)
        return bytes(chunks)

    def close_connection(self, conn):
        conn.close()
    
    def close(self):
        self.sock.close()