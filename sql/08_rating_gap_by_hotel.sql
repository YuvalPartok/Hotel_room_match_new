-- Within each hotel, how far is a supplier's rating from the other suppliers'?
-- Comparing inside a hotel removes the effect of hotel quality.
WITH hotel_supplier AS (
    SELECT s.hotel_id, s.supplier, AVG(s.rating) AS mean_rating
    FROM listings s
    WHERE s.rating IS NOT NULL
      AND NOT EXISTS (
          SELECT 1 FROM impossible_values i
          WHERE i.listing_id = s.listing_id AND i.field = 'rating'
      )
    GROUP BY s.hotel_id, s.supplier
)
SELECT
    a.hotel_id,
    a.supplier,
    a.mean_rating                            AS supplier_rating,
    AVG(b.mean_rating)                       AS other_suppliers_rating,
    a.mean_rating - AVG(b.mean_rating)       AS gap,
    LIST(b.supplier ORDER BY b.supplier)     AS compared_with
FROM hotel_supplier a
JOIN hotel_supplier b ON a.hotel_id = b.hotel_id AND a.supplier <> b.supplier
GROUP BY a.hotel_id, a.supplier, a.mean_rating
ORDER BY a.hotel_id, a.supplier;
