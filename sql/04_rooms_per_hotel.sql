-- How many rooms does each hotel have?
-- Listings repeat the same room, so real rooms come from the canonical table
-- (used here for description only, never as a model feature).
WITH rooms AS (
    SELECT hotel_id, hotel_name, city, country,
           COUNT(*)                  AS rooms,
           COUNT(DISTINCT room_type) AS room_types
    FROM canonical_rooms
    GROUP BY ALL
),
listing_counts AS (
    SELECT hotel_id, COUNT(*) AS listings
    FROM listings
    GROUP BY hotel_id
)
SELECT
    r.*,
    COALESCE(l.listings, 0)                       AS listings,
    ROUND(COALESCE(l.listings, 0) / r.rooms, 1)   AS listings_per_room
FROM rooms r
LEFT JOIN listing_counts l USING (hotel_id)
ORDER BY rooms DESC, hotel_id;
