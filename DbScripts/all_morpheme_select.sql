CREATE DEFINER=`russ`@`%` PROCEDURE `all_morpheme_select`()
BEGIN
	select MorphemeId, value from Morpheme;
END