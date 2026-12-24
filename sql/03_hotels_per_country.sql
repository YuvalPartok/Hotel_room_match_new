-- How many hotels are there in each country?
SELECT
    country,
    COUNT(DISTINCT hotel_id) AS hotels,
    COUNT(DISTINCT city)     AS cities,
    COUNT(*)                 AS listings
FROM listings
GROUP BY country
ORDER BY hotels DESC, country;
