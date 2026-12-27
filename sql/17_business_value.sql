-- Estimated value = mean price gap x rooms with more than one listing.
-- The gap is averaged inside each room first, so that a room with five suppliers
-- (ten comparisons) does not count ten times as much as a room with two.
WITH room_gaps AS (
    SELECT matched_room_id, AVG(price_gap_usd) AS gap FROM price_gaps GROUP BY matched_room_id
),
average_gap AS (
    SELECT AVG(gap) AS mean_gap_usd, COUNT(*) AS rooms_with_price_comparison FROM room_gaps
),
rooms AS (
    SELECT matched_room_id, COUNT(*) AS listings FROM matched GROUP BY matched_room_id
),
several AS (
    SELECT COUNT(*) AS rooms_with_several_listings FROM rooms WHERE listings > 1
)
SELECT
    mean_gap_usd,
    rooms_with_price_comparison,
    rooms_with_several_listings,
    mean_gap_usd * rooms_with_several_listings AS estimated_value_usd
FROM average_gap CROSS JOIN several;
