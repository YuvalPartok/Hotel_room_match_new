-- Blocking: which pairs of listings are worth comparing?
-- Same hotel, different suppliers, and EITHER the same room type OR nearly the
-- same size. A missing value never matches, so it cannot create a pair.
SELECT
    a.hotel_id,
    a.listing_id                                   AS listing_a,
    b.listing_id                                   AS listing_b,
    COALESCE(a.room_type = b.room_type, FALSE)     AS same_type,
    COALESCE(abs(a.room_size_sqm - b.room_size_sqm)
             <= s.size_tolerance * greatest(a.room_size_sqm, b.room_size_sqm),
             FALSE)                                AS similar_size
FROM clean a
JOIN clean b
  ON a.hotel_id = b.hotel_id
 AND a.supplier <> b.supplier
 AND a.listing_id < b.listing_id                   -- each pair once
CROSS JOIN blocking_settings s
WHERE same_type OR similar_size
ORDER BY listing_a, listing_b;
