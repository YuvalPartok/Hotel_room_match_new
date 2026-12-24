-- Which room types does each hotel offer? (true types, from the canonical table)
SELECT hotel_id, hotel_name, room_type, COUNT(*) AS rooms
FROM canonical_rooms
GROUP BY hotel_id, hotel_name, room_type
ORDER BY hotel_id, rooms DESC, room_type;
