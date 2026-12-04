from api.cache import TTLCache


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_value_expires_after_ttl():
    clock = FakeClock()
    cache = TTLCache(clock=clock)
    cache.set("k", "v", ttl=60)
    assert cache.get("k") == "v"
    clock.now += 59
    assert cache.get("k") == "v"
    clock.now += 1
    assert cache.get("k") is None
    assert len(cache) == 0


def test_zero_ttl_is_not_stored():
    cache = TTLCache()
    cache.set("k", "v", ttl=0)
    assert cache.get("k") is None


def test_oldest_entry_is_evicted_when_full():
    cache = TTLCache(max_items=2)
    cache.set("a", "1", ttl=60)
    cache.set("b", "2", ttl=60)
    cache.set("c", "3", ttl=60)
    assert cache.get("a") is None
    assert cache.get("b") == "2"
    assert cache.get("c") == "3"


def test_clear():
    cache = TTLCache()
    cache.set("a", "1", ttl=60)
    cache.clear()
    assert len(cache) == 0
