from typing import List, Tuple

def convert_to_gaps(numbers: List[int]) -> List[int]:
    """Converts sorted list to gaps."""
    if not numbers: return []
    gaps = [numbers[0]] + [numbers[i] - numbers[i-1] for i in range(1, len(numbers))]
    return gaps

def convert_from_gaps(gaps: List[int]) -> List[int]:
    """Converts gaps back to absolute IDs."""
    if not gaps: return []
    absolutes = [gaps[0]]
    for i in range(1, len(gaps)): absolutes.append(absolutes[-1] + gaps[i])
    return absolutes

def encode_varbyte(gaps: List[int]) -> bytes:
    """Encodes integer gaps using Variable-Byte."""
    all_bytes = bytearray()
    for number in gaps:
        bytes_list = []
        while True:
            byte = number & 0x7F; number >>= 7
            if number == 0: byte |= 0x80; bytes_list.append(byte); break
            else: bytes_list.append(byte)
        all_bytes.extend(reversed(bytes_list))
    return bytes(all_bytes)

def decode_varbyte(compressed_bytes: bytes) -> List[int]:
    """Decodes Variable-Byte encoded stream."""
    numbers = []; current_number = 0
    for byte in compressed_bytes:
        is_last = byte & 0x80; payload = byte & 0x7F
        current_number = (current_number << 7) | payload
        if is_last: numbers.append(current_number); current_number = 0
    return numbers