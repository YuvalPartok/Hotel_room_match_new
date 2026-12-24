-- Raw average rating per supplier. This can mislead: suppliers do not sell the
-- same mix of hotels. Query 08 gives the fair comparison.
SELECT
    s.supplier,
    COUNT(*)                  AS rated_listings,
    ROUND(AVG(s.rating), 2)   AS mean_rating,
    ROUND(MEDIAN(s.rating), 2) AS median_rating
FROM listings s
WHERE s.rating IS NOT NULL
  AND NOT EXISTS (
      SELECT 1 FROM impossible_values i
      WHERE i.listing_id = s.listing_id AND i.field = 'rating'
  )
GROUP BY s.supplier
ORDER BY mean_rating DESC;
