from dataclasses import field
from secrets import token_hex

rand_id = lambda: field(default_factory=lambda: token_hex(8))
