import time
import threading
import torch
import torch.nn as nn
from communication.socket_backend import SocketBackend

class Communicator:
    def __init__(self, rank, world_size):
        self.rank = rank
        self.world_size = world_size
        self.peer_ranks = [i for i in range(world_size) if i != rank]
        self.peer_connections = {peer_rank: None for peer_rank in self.peer_ranks}
        self.backend = SocketBackend(host='localhost', port=12345 + rank)
        self.establish_connections()
        
    def establish_connections(self):
        self.backend.listen(self.world_size)
        
        def accept_loop():
            # Expect connections from ranks < self.rank
            for _ in range(self.rank):
                conn = self.backend.accept_connection()
                peer_rank = self.backend.receive_data(conn)
                self.peer_connections[peer_rank] = conn
                
        t = threading.Thread(target=accept_loop)
        t.start()
        
        # Connect to higher ranks
        for peer in range(self.rank + 1, self.world_size):
            conn = None
            while conn is None:
                try:
                    conn = self.backend.connect(12345 + peer)
                except ConnectionRefusedError:
                    time.sleep(0.1)
            self.backend.send_data(conn, self.rank)
            self.peer_connections[peer] = conn
            
        t.join()
        print(f"Rank {self.rank} established all connections.")
    
    def send(self, data, dst):
        peer_conn = self.peer_connections.get(dst)
        if peer_conn is None:
            raise ValueError(f"No connection to peer {dst}")
        self.backend.send_data(peer_conn, data)

    def recv(self, src, out=None):
        peer_conn = self.peer_connections.get(src)
        if peer_conn is None:
            raise ValueError(f"No connection to peer {src}")
        received_data = self.backend.receive_data(peer_conn, buffer_size=1024)
        
        if out is not None and isinstance(received_data, torch.Tensor) and isinstance(out, torch.Tensor):
            out.copy_(received_data)
            return out
        return received_data
    
    def broadcast(self, data, src=0):
        if self.rank == src:
            for peer_rank in self.peer_ranks:
                self.send(data, peer_rank)
            return data
        else:
            return self.recv(src)

    def all_reduce(self, tensor, op='sum'):
        # Basic implementation using rank 0 as parameter server (reduce + broadcast)
        if self.rank == 0:
            accumulated = tensor.clone()
            for peer in self.peer_ranks:
                received = self.recv(peer)
                if op == 'sum':
                    accumulated += received
            tensor.copy_(accumulated)
            self.broadcast(tensor, src=0)
        else:
            self.send(tensor, dst=0)
            result = self.broadcast(None, src=0)
            tensor.copy_(result)
        return tensor