-- What is the nightly price range in each hotel, in USD?
-- Missing and impossible prices are left out.
SELECT
    s.hotel_id, s.hotel_name, s.city, s.country,
    COUNT(*)                         AS priced_listings,
    ROUND(MIN(s.price_usd), 0)       AS min_price,
    ROUND(MEDIAN(s.price_usd), 0)    AS median_price,
    ROUND(MAX(s.price_usd), 0)       AS max_price
FROM listings_std s
WHERE s.price_usd IS NOT NULL
  AND NOT EXISTS (
      SELECT 1 FROM impossible_values i
      WHERE i.listing_id = s.listing_id AND i.field = 'price_usd'
  )
GROUP BY s.hotel_id, s.hotel_name, s.city, s.country
ORDER BY median_price DESC, s.hotel_id;
