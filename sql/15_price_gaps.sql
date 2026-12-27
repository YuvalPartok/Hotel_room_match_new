-- Price differences between suppliers for the same matched room.
-- Only like-for-like offers are compared: the meal plan and the refund rule must
-- be known and equal, otherwise part of the gap would just pay for breakfast.
SELECT
    a.matched_room_id,
    a.hotel_id,
    least(a.supplier, b.supplier)       AS supplier_1,
    greatest(a.supplier, b.supplier)    AS supplier_2,
    abs(a.price_usd - b.price_usd)      AS price_gap_usd,
    abs(a.price_usd - b.price_usd) / least(a.price_usd, b.price_usd) AS price_gap_share
FROM matched a
JOIN matched b
  ON a.matched_room_id = b.matched_room_id
 AND a.supplier <> b.supplier
 AND a.listing_id < b.listing_id
WHERE a.meals = b.meals
  AND a.refundable = b.refundable
  AND a.price_usd IS NOT NULL
  AND b.price_usd IS NOT NULL
ORDER BY a.matched_room_id, a.listing_id, b.listing_id;
